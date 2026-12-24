"""CPU checks for the offline matrix: every arm kind, W/P/S point and fresh parity."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_pool
from experiments import sensitivity_ablation as matrix
from deltacache.backends.variants import ParameterizedPlainGraphEraserAdapter
from deltacache.workloads.online_traces import queries, targets, trace_seeds
from tests.test_coordinator import deltacache_pool
from tests.test_visible_window_driver import reverse_ready

FULL_ARMS = ('deltacache_w4_p4', 'base_w4_p4', 'deltacache_no_norm_cache_w4_p4', 'deltacache_no_speculation_w4_p4', 'deltacache_pipeline_w4_p4',
             'deltacache_w1_p4', 'base_w1_p4', 'deltacache_w8_p4', 'base_w8_p4', 'deltacache_w4_p1', 'base_w4_p1',
             'deltacache_w4_p2', 'base_w4_p2')


class MatrixDeltaCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        cls.data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data

    def setUp(self):
        for module in [native.pilot, sliding_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def backends(self, shards):
        settings = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.', stream_id='matrix-cpu',
            seed=41169, device='cpu', num_shards=shards, shard_epochs=2, hidden_channels=8)
        original = ParameterizedPlainGraphEraserAdapter(settings, self.data)
        optimized = ParameterizedPlainGraphEraserAdapter(replace(settings, reuse_owner_predictions=True), self.data)
        return original, optimized, original.initial_state()

    def stream(self, parent, workload, deletions=8):
        seeds = trace_seeds('synthetic_smoke', 41169, workload, 0)
        selected = targets(parent.data.train_mask.numpy(), parent.shard_assignment.numpy(), count=deletions,
                           workload=workload, stream_seed=seeds['targets'])
        query_steps = queries(parent.data.test_mask.nonzero(as_tuple=True)[0].numpy(), count=deletions,
                              query_seed=seeds['queries'])
        requests = tuple(native.pilot.DeletionRequest(f'matrix:cpu:{workload}:{i}:{t}', i, t)
                         for i, t in enumerate(selected))
        return requests, query_steps

    def test_parse_arm(self):
        self.assertEqual(matrix.parse_arm('deltacache_no_norm_cache_w4_p2'), ('deltacache_no_norm_cache', 4, 2))
        self.assertEqual(matrix.parse_arm('base_w1_p4'), ('base', 1, 4))
        for bad in ('deltacache_w3_p4', 'deltacache_w4_p3', 'v7_w4_p4', 'deltacache_w4', 'distinct_owner_batch_w4'):
            with self.assertRaises(ValueError):
                matrix.parse_arm(bad)

    def test_every_arm_matches_fresh_at_every_shard_count(self):
        for shards, arms in ((20, FULL_ARMS), (10, FULL_ARMS[:2]), (40, FULL_ARMS[:2])):
            original, optimized, parent = self.backends(shards)
            pools = {workers: deltacache_pool(original, workers) for workers in (1, 2, 4)}
            for index, workload in enumerate(matrix.WORKLOADS):
                with self.subTest(shards=shards, workload=workload), tempfile.TemporaryDirectory() as tmp:
                    requests, query_steps = self.stream(parent, workload)
                    rows = matrix.run_stream(Path(tmp), arms=arms, original=original, optimized=optimized,
                        parent=parent, requests=requests, query_steps=query_steps, pools=pools, repeats=1,
                        order_seed=index, row_fields=dict(dataset='synthetic_smoke', shards=shards, workload=workload))
                    self.assertEqual(sorted(r['arm'] for r in rows), sorted(arms))
                    self.assertTrue(all(r['mismatches'] == 0 and r['loop_seconds'] > 0 for r in rows))
                    self.assertEqual(len(list(Path(tmp).glob('*_audit.json'))), len(arms))
                    by_arm = {r['arm']: r for r in rows}
                    # Every committed request is either a validated worker candidate or a fallback.
                    for row in rows:
                        self.assertEqual(row['realized_reuse'] + row['invalidated_candidates'], len(requests))
                    self.assertEqual(by_arm['base_w4_p4']['invalidated_candidates'], 0)
                    if 'deltacache_w4_p1' in by_arm:
                        self.assertEqual(by_arm['deltacache_w4_p1']['workers'], 1)
                        self.assertEqual(by_arm['deltacache_w1_p4']['max_visible'], 1)


if __name__ == '__main__':
    unittest.main()
