import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from experiments import load_calibration as runner
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from tests.test_visible_window_driver import cpu_pool, reverse_ready


class ServiceBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner.common.torch.set_num_threads(2)
        cls.data=runner.common.load_dataset('synthetic_smoke','.',split_seed=2024).data
        cls.config=runner.common.BackendConfig(dataset='synthetic_smoke',data_root='.',
            stream_id='service-cpu',seed=41169,device='cpu',num_shards=10,shard_epochs=2,hidden_channels=8)
        cls.original=runner.ParameterizedPlainGraphEraserAdapter(cls.config,cls.data)
        cls.optimized=runner.ParameterizedPlainGraphEraserAdapter(replace(cls.config,reuse_owner_predictions=True),cls.data)
        cls.parent=cls.original.initial_state()
        cls.requests=tuple(runner.common.requests_for(cls.parent,'interleaved_same_owner'))
        nodes=tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:32].tolist())
        cls.queries=tuple((nodes,) for _ in cls.requests)

    def setUp(self):
        for module in (runner.native.pilot,launch_ready_pool,visible_window_pool):
            context=patch.object(module,'wait',reverse_ready);context.start();self.addCleanup(context.stop)

    def test_streamed_oracle_and_output_hash_mode_match_historical_fresh(self):
        gold=runner.pilot.execute(self.original,self.parent,self.requests,self.queries,'fresh',None,reference=[])
        stream=runner.fresh_oracle(self.original,self.parent,self.requests,self.queries)
        self.assertEqual(stream['output_hashes'],gold['output_hashes'])
        self.assertEqual(stream['final_state'],gold['final_state'])
        ref=[r['observed'] for r in gold['prefixes']]
        for arm in ('legacy_parallel','method'):
            backend=self.original if arm=='legacy_parallel' else self.optimized
            retained=runner.execution.execute(backend,self.parent,self.requests,self.queries,arm,
                cpu_pool(self.original,2),window=8,reference=ref)
            streamed=runner.execution.execute(backend,self.parent,self.requests,self.queries,arm,
                cpu_pool(self.original,2),window=8,reference=ref,stream_output_hashes=True)
            self.assertEqual(retained['output_hashes'],streamed['output_hashes'])
            self.assertEqual(retained['final_state'],streamed['final_state'])
            self.assertEqual(sum(p['phase']=='output_hash' for p in streamed['phases']),8)

    def test_synthetic_cli_runs_full_matrix_without_consuming_confirmation_seeds(self):
        real_config=runner.common.BackendConfig
        def cpu_config(**kwargs):
            kwargs['device']='cpu'
            return real_config(**kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)/'new-run'
            argv=['load_calibration','--dataset','synthetic_smoke','--data-root','.',
                '--out',str(out),'--workloads','uniform','repeated','--deletions','7',
                '--window','8','--workers','1','--shards','10']
            with patch.object(sys,'argv',argv),patch.object(runner.common,'BackendConfig',cpu_config), \
                    patch.object(runner,'VisiblePool',lambda backend,devices,threads:cpu_pool_with_close(backend,len(devices))), \
                    patch.object(runner.common.torch.cuda,'max_memory_allocated',return_value=0),redirect_stdout(io.StringIO()):
                runner.main()
            state=json.loads((out/'status.json').read_text())
            self.assertEqual(state['status'],'COMPLETE')
            self.assertEqual(state['rows'],4)
            cfg=json.loads((out/'config.json').read_text())
            self.assertEqual(cfg['settings']['seed'],41169)
            self.assertTrue(cfg['stream_output_hashes'])

    def test_bad_calibration_and_method_gates_fail_before_running(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'calibration.json'
            good=dict(status='COMPLETE',dataset='pubmed',
                dataset_tensor_sha256='a'*64,window=4,workers=4,shards=20,deletions=64,repeats=3,
                model_seed=41169,shard_epochs=100,stream_output_hashes=True,
                loop_seconds=[10.,11.,12.],reference_requests_per_second=64/11)
            (path.parent/'status.json').write_text(json.dumps(dict(status='COMPLETE',rows=3)))
            (path.parent/'stream_0').mkdir()
            (path.parent/'config.json').write_text(json.dumps(dict(scope='baseline calibration',episode=991)))
            (path.parent/'stream_0/schedule.json').write_text(json.dumps(dict(episode=991)))
            evidence=dict(output_hashes=[{'output':'a'*64,'queries':[]}]*64,final_state='b'*64)
            (path.parent/'stream_0/oracle.json').write_text(json.dumps(evidence))
            for repeat,seconds in enumerate(good['loop_seconds']):
                (path.parent/'stream_0'/f'legacy_parallel_repeat_{repeat}.json').write_text(json.dumps(dict(elapsed_ns=int(seconds*1e9),**evidence)))
            path.write_text(json.dumps(good));self.assertEqual(runner.read_calibration(path,'a'*64),good)
            for field,value in [('status','RUNNING'),
                                ('reference_requests_per_second',8.),('loop_seconds',[10.,11.]),('shards',10)]:
                path.write_text(json.dumps({**good,field:value}))
                with self.assertRaises(ValueError):runner.read_calibration(path,'a'*64)
            with patch.object(sys,'argv',['load_calibration','--dataset','pubmed','--data-root','.',
                    '--out',str(Path(temporary)/'must-not-run')]),redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):runner.main()
            self.assertFalse((Path(temporary)/'must-not-run').exists())
            path.write_text(json.dumps(good))
            (path.parent/'status.json').write_text(json.dumps(dict(status='RUNNING',rows=3)))
            with self.assertRaises(ValueError):runner.read_calibration(path,'a'*64)

    def test_latency_metrics_use_arrival_to_completion_and_keep_idle_time(self):
        result=dict(elapsed_ns=4_000_000_000,timeline=[dict(arrival_ns=1_000_000_000,
            queue_wait_ns=500_000_000,commit_latency_ns=2_000_000_000,query_latency_ns=3_000_000_000,
            query_complete_ns=4_000_000_000,arrived_uncommitted_after_query=0)])
        report=runner.latency_summary(result)
        self.assertEqual(report['throughput_requests_per_second'],.25)
        self.assertEqual(report['commit_latency_p95_seconds'],2.)
        self.assertEqual(report['query_latency_p99_seconds'],3.)
        self.assertEqual(report['drain_after_last_arrival_seconds'],3.)


def cpu_pool_with_close(backend,workers):
    pool=cpu_pool(backend,workers)
    pool.close=lambda:None
    return pool


if __name__=='__main__':unittest.main()
