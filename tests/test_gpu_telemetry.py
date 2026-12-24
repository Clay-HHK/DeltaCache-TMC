import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from deltacache.execution.gpu_telemetry import ANCHOR, DeviceTrace, ResourceSampler, activity_summary, union_us


class ResourceTelemetryTests(unittest.TestCase):
    def test_activity_unions_processes_per_device_and_excludes_cpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name,start in [('coordinator',100),('worker',105)]:
                path=root/(name+'.trace.json')
                # Exact anchor for an independently known 15us union [100,115].
                events=[dict(name=ANCHOR,ph='X',ts=0,dur=0,cat='user_annotation'),
                    dict(name='kernel',cat='kernel',ph='X',ts=start,dur=10,args=dict(device=0)),
                    dict(name='cpu-long',cat='cpu_op',ph='X',ts=0,dur=999999,args={})]
                path.write_text(json.dumps(dict(traceEvents=events)))
                path.with_suffix('.clock.json').write_text(json.dumps(dict(anchor_monotonic_ns=0,cuda_expected=True)))
            report=activity_summary(root)
            self.assertEqual(report['devices']['0']['activity_seconds'],15/1e6)
            self.assertEqual(report['devices']['0']['alignment_lower_bound_seconds'],15/1e6)
            # Nonzero host-anchor intervals must bound the union rather than
            # silently treating different process clocks as exactly aligned.
            events[0]['dur']=2
            path.write_text(json.dumps(dict(traceEvents=events)))
            bounded=activity_summary(root)['devices']['0']
            self.assertLessEqual(bounded['alignment_lower_bound_seconds'],bounded['activity_seconds'])
            self.assertLessEqual(bounded['activity_seconds'],bounded['alignment_upper_bound_seconds'])
            events[0]['ts']=float('nan')
            path.write_text(json.dumps(dict(traceEvents=events)))
            with self.assertRaisesRegex(ValueError,'clock anchor'):activity_summary(root)
            events[0]['ts']=0
            events[1]['cat']='cpu_op'
            path.write_text(json.dumps(dict(traceEvents=events)))
            with self.assertRaisesRegex(ValueError,'No CUDA activity'):activity_summary(root)

    def test_real_cpu_trace_has_clock_anchor_and_no_false_gpu_claim(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            trace=DeviceTrace(root/'cpu.trace.json',False).start()
            torch.arange(100).sum().item()
            trace.stop()
            report=activity_summary(root)
            self.assertEqual(report['status'],'CPU_TRACE_ONLY')
            self.assertFalse(report['devices'])
            self.assertGreaterEqual(report['traces'][0]['clock_offset_uncertainty_us'],0)

    def test_sampler_sums_simultaneous_rss_not_distinct_process_peaks(self):
        sampler=ResourceSampler([1,2],[0])
        sampler.rows=[dict(covered_pids=2,simultaneous_rss_sum_bytes=11),
                      dict(covered_pids=2,simultaneous_rss_sum_bytes=12)]
        sampler.gpu_rows=[dict(device_used_bytes={'0':7}),dict(device_used_bytes={'0':9})]
        class Thread:
            def join(self,timeout):pass
            def is_alive(self):return False
        sampler.thread=Thread()
        with patch.object(sampler,'_sample'):
            result=sampler.stop()
        self.assertEqual(result['sampled_peak_simultaneous_rss_bytes'],12)
        self.assertEqual(result['sampled_peak_device_used_bytes'],{'0':9})
        self.assertTrue(result['coverage_complete_all_samples'])

    def test_overlapping_and_invalid_intervals(self):
        self.assertEqual(union_us([(0,10),(2,4),(8,20),(30,35)]),25)
        for interval in [[(3,2)],[(float('nan'),3)]]:
            with self.assertRaises(ValueError):union_us(interval)


if __name__=='__main__':unittest.main()
