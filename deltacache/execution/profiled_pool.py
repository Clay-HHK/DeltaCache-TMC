"""Optional instrumented worker pool; original baseline modules are untouched.

Use for resource diagnostics, not as a replacement for uninstrumented timing.
The training/owner-chain/cold-prefix operations match native.worker_main.
Extra CUDA events, clocks and RSS observations are explicitly measured costs.
"""
from __future__ import annotations

import os
from pathlib import Path
import time
import traceback
from dataclasses import replace

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution.visible_window_pool import VisiblePool


def rss_bytes(pid=None):
    """Current resident bytes on Linux; unavailable is None, never zero."""
    try:
        return int(Path(f'/proc/{pid or os.getpid()}/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    except (FileNotFoundError, IndexError, ValueError, OSError):
        return None


def worker_main(connection, backend_blob, device_text, threads):
    torch, pilot = native.torch, native.pilot
    trace=None
    try:
        torch.set_num_threads(threads)
        backend=native.pickle.loads(backend_blob)
        backend.device=torch.device(device_text)
        cuda=backend.device.type=='cuda'
        if cuda:
            torch.cuda.set_device(backend.device)
            torch.ones(1,device=backend.device).sum().item()
        service=pilot.GraphAwareDeltaCache(backend,auto_publish_query_cache=False)
        connection.send(('ready',os.getpid()))
        while True:
            operation,payload=connection.recv()
            if operation=='close':return
            if operation=='profile_start':
                if trace is not None:raise ValueError('Profile already running')
                from deltacache.execution.gpu_telemetry import DeviceTrace
                trace=DeviceTrace(Path(payload),cuda).start()
                connection.send(('profile_started',os.getpid()))
                continue
            if operation=='profile_stop':
                if trace is None:raise ValueError('No active profile')
                trace.stop();trace=None
                connection.send(('profile_stopped',os.getpid()))
                continue
            if operation!='load':raise ValueError(operation)
            loaded_start=time.perf_counter_ns()
            context,view,mode,requests=native.pickle.loads(payload)
            if mode not in ('native','native_compact','parallel'):
                raise ValueError('Unsupported resource mode')
            if mode in ('native','native_compact') and requests[0].step<4:
                backend._cold_tensor_digests=None
            if mode=='native_compact':view=native.unpack_cold_view(backend,view)
            connection.send(('loaded',time.perf_counter_ns()-loaded_start))
            operation,_=connection.recv()
            if operation!='go':raise ValueError(operation)
            for request in requests:
                pilot.sync(backend.device)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(backend.device)
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record()
                started=time.perf_counter_ns()
                if mode in ('native','native_compact'):
                    result=native.build_cold_prefix_candidate(backend,context,view,request)
                else:
                    owner,model,_=backend.retrain_owner(view,request)
                    result=dict(request_id=request.request_id,target=request.target_node,owner=owner,
                        base_version=view.shard_versions[owner],model=model.cpu())
                    view=service._logical_successor(view,replace(request,step=view.step),owner,model)
                if cuda:end.record()
                pilot.sync(backend.device)
                finished=time.perf_counter_ns()
                packed=native.pickle.dumps(result,protocol=native.pickle.HIGHEST_PROTOCOL)
                cache=getattr(backend,'_cold_tensor_digests',None)
                row=dict(step=request.step,device=device_text,pid=os.getpid(),
                    build_start_monotonic_ns=started,build_end_monotonic_ns=finished,
                    compute_ns=finished-started,result_bytes=len(packed),
                    cuda_event_elapsed_ms=begin.elapsed_time(end) if cuda else None,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(backend.device) if cuda else None,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(backend.device) if cuda else None,
                    rss_after_build_bytes=rss_bytes(),
                    resident_static_input_bytes=sum(getattr(backend._data,k).nelement()*getattr(backend._data,k).element_size() for k in ('x','y')),
                    digest_snapshot_bytes=getattr(cache,'snapshot_bytes',0),
                    result_serialized_monotonic_ns=time.perf_counter_ns())
                connection.send(('result',request.step,packed,row))
    except BaseException:
        try:connection.send(('error',traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:
        if trace is not None:
            try:trace.stop()
            except Exception:pass
        connection.close()


class ResourcePool(VisiblePool):
    def __init__(self,backend,devices,threads):
        self.transport_backend=backend
        self.workers,self.cache,self.rows=[],{},[]
        self.pending=set()
        self.transferred_bytes=0
        context=native.mp.get_context('spawn')
        blob=native.pickle.dumps(backend,protocol=native.pickle.HIGHEST_PROTOCOL)
        try:
            for device in devices:
                parent,child=context.Pipe()
                process=context.Process(target=worker_main,args=(child,blob,device,threads))
                process.start();child.close()
                self.workers.append((process,parent))
            for _,connection in self.workers:self.receive(connection,'ready')
        except BaseException:
            self.close();raise

    def start_profile(self, directory):
        if self.pending or self.cache:raise RuntimeError('Pool must drain before profiling')
        for process,connection in self.workers:
            connection.send(('profile_start',str(Path(directory)/f'worker_{process.pid}.trace.json')))
        for _,connection in self.workers:self.receive(connection,'profile_started')

    def stop_profile(self):
        if self.pending or self.cache:raise RuntimeError('Pool must drain before ending profiling')
        for _,connection in self.workers:connection.send(('profile_stop',None))
        for _,connection in self.workers:self.receive(connection,'profile_stopped')
