"""Separate diagnostic RSS/device samples and clock-bounded CUDA traces."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

ANCHOR = 'deltacache_host_clock_anchor'


class DeviceTrace:
    def __init__(self, path: Path, cuda: bool):
        self.path, self.cuda = Path(path), cuda

    def start(self):
        import torch
        self.path.parent.mkdir(parents=True,exist_ok=True)
        activities=[torch.profiler.ProfilerActivity.CPU]
        if self.cuda:activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.profiler=torch.profiler.profile(activities=activities,record_shapes=False,profile_memory=False,with_stack=False)
        self.profiler.__enter__()
        with torch.profiler.record_function(ANCHOR):
            self.anchor_ns=time.perf_counter_ns()
        return self

    def stop(self):
        self.profiler.__exit__(None,None,None)
        self.profiler.export_chrome_trace(str(self.path))
        self.path.with_suffix('.clock.json').write_text(json.dumps(dict(anchor_monotonic_ns=self.anchor_ns,
            pid=os.getpid(),cuda_expected=self.cuda,scope='Anchor lies within the recorded CPU event; offset is interval-bounded'),indent=2)+'\n')


class ResourceSampler:
    def __init__(self, pids, devices, *, interval=.05, gpu_interval=.2):
        self.pids,self.devices=tuple(pids),tuple(devices)
        self.interval,self.gpu_interval=interval,gpu_interval
        self.rows,self.gpu_rows,self.errors=[],[],[]
        self.event=threading.Event()

    def _sample(self, gpu):
        started=time.perf_counter_ns()
        rss={}
        for pid in self.pids:
            try:rss[str(pid)]=int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,ValueError,IndexError) as error:self.errors.append(dict(pid=pid,error=repr(error)))
        self.rows.append(dict(start_ns=started,end_ns=time.perf_counter_ns(),rss_bytes=rss,
                             covered_pids=len(rss),simultaneous_rss_sum_bytes=sum(rss.values())))
        if gpu:
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],
                    capture_output=True,text=True,timeout=5,check=True)
                values={int(line.split(',')[0]):int(line.split(',')[1])*1024**2 for line in result.stdout.splitlines()}
                self.gpu_rows.append(dict(start_ns=started,end_ns=time.perf_counter_ns(),
                    device_used_bytes={str(d):values[d] for d in self.devices}))
            except (OSError,subprocess.SubprocessError,ValueError,KeyError) as error:
                self.errors.append(dict(gpu_sample_error=repr(error)))

    def start(self):
        self._sample(True)
        def loop():
            next_gpu=time.monotonic()+self.gpu_interval
            while not self.event.wait(self.interval):
                now=time.monotonic();sample_gpu=now>=next_gpu
                self._sample(sample_gpu)
                if sample_gpu:next_gpu=now+self.gpu_interval
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
        return self

    def stop(self):
        self.event.set();self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError('Resource sampler did not stop')
        self._sample(True)
        return dict(pids=self.pids,devices=self.devices,requested_rss_interval_seconds=self.interval,
            requested_gpu_interval_seconds=self.gpu_interval,rss_samples=self.rows,gpu_samples=self.gpu_rows,errors=self.errors,
            coverage_complete_all_samples=all(r['covered_pids']==len(self.pids) for r in self.rows),
            sampled_peak_simultaneous_rss_bytes=max((r['simultaneous_rss_sum_bytes'] for r in self.rows
                if r['covered_pids']==len(self.pids)),default=None),
            sampled_peak_device_used_bytes={str(d):max((r['device_used_bytes'][str(d)] for r in self.gpu_rows),default=None)
                for d in self.devices},
            scope='Diagnostic sampler overhead included; sampled peaks, not exact maxima; device used bytes include driver/context/reservations')


def union_us(intervals):
    total=0.;end=None
    for start,finish in sorted(intervals):
        if not math.isfinite(start) or not math.isfinite(finish) or finish<start:
            raise ValueError('Invalid activity interval')
        if end is None or start>end:
            total+=finish-start;end=finish
        elif finish>end:
            total+=finish-end;end=finish
    return total


def activity_summary(directory: Path):
    """Union activity across all processes per device, retaining clock bounds."""
    intervals,lower,upper={}, {}, {}
    sources=[]
    for path in sorted(Path(directory).glob('*.trace.json')):
        clock=json.loads(path.with_suffix('.clock.json').read_text())
        events=json.loads(path.read_text())['traceEvents']
        anchor=[e for e in events if e.get('name')==ANCHOR and e.get('ph')=='X']
        if (len(anchor)!=1 or not math.isfinite(anchor[0].get('ts',float('nan')))
                or not math.isfinite(anchor[0].get('dur',float('nan'))) or anchor[0]['dur']<0
                or not math.isfinite(clock.get('anchor_monotonic_ns',float('nan')))):
            raise ValueError('Trace lacks a unique interval clock anchor')
        a=anchor[0];center=clock['anchor_monotonic_ns']/1000
        low_offset=center-a['ts']-a['dur'];high_offset=center-a['ts'];middle=(low_offset+high_offset)/2
        found=0
        for e in events:
            if e.get('ph')!='X' or e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset'):continue
            start,finish=float(e['ts']),float(e['ts'])+float(e['dur'])
            if not math.isfinite(start) or not math.isfinite(finish) or finish<start:
                raise ValueError('Invalid CUDA activity duration')
            device=str(e['args']['device'])
            intervals.setdefault(device,[]).append((start+middle,finish+middle))
            upper.setdefault(device,[]).append((start+low_offset,finish+high_offset))
            if finish+low_offset>=start+high_offset:
                lower.setdefault(device,[]).append((start+high_offset,finish+low_offset))
            found+=1
        if clock['cuda_expected'] and not found:
            raise ValueError('No CUDA activity observed in expected GPU trace; do not substitute worker wall')
        sources.append(dict(file=path.name,cuda_events=found,clock_offset_uncertainty_us=high_offset-low_offset))
    if not sources:raise ValueError('No device traces')
    return dict(status='OBSERVED_CUDA_ACTIVITY' if intervals else 'CPU_TRACE_ONLY',traces=sources,devices={d:dict(
        activity_seconds=union_us(intervals[d])/1e6,
        alignment_lower_bound_seconds=union_us(lower.get(d,[]))/1e6,
        alignment_upper_bound_seconds=union_us(upper[d])/1e6) for d in intervals},
        scope='Per-device union of traced kernels/memcpy/memset, including coordinator and workers; profiler overhead is diagnostic')
