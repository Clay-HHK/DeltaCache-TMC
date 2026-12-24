"""CPU checks for the E2 online runner: every arm, arrivals and withdrawals, committed-fresh parity."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_pool
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from experiments import online_service as runner
from deltacache.execution.shared_pool import SharedPool
from tests.test_coordinator import DELTACACHECPUConnection
from tests.test_sliding_window_driver import TickClock
from tests.test_visible_window_driver import CPUConnection, reverse_ready

CONFIG = dict(validator='owner_scope', coordinator='base', window=4, same_owner='parallel', repair=True, method='no_new')
V5_ARMS = tuple(name for name in runner.ARMS if not name.startswith(('deltacache_', 'merged_deletion')))
DELTACACHE_ARMS = ('parallel_reference_w2', 'parallel_reference_w4', 'parallel_reference_w8', 'deltacache_w2', 'deltacache_w4', 'deltacache_w8', 'distinct_owner_batch_w4')


def cpu_shared_pool(backend, workers):
    pool = SharedPool.__new__(SharedPool)
    pool.transport_backend = backend
    pool.builds = []
    pool.workers = [(None, CPUConnection(backend, pool.builds)) for _ in range(workers)]
    pool.pending, pool.cache, pool.rows, pool.busy = set(), {}, [], {}
    pool.transferred_bytes = 0
    return pool


def cpu_deltacache_pool(backend, workers):
    pool = cpu_shared_pool(backend, workers)
    pool.workers = [(None, DELTACACHECPUConnection(backend, pool.builds)) for _ in range(workers)]
    return pool


class PipelineServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        settings = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.', stream_id='service-cpu',
            seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(settings, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(settings, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(native.common.requests_for(cls.parent, 'interleaved_same_owner'))
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:4].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)

    def setUp(self):
        for module in [native.pilot, launch_ready_pool, visible_window_pool, sliding_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def test_all_arms_match_committed_fresh_under_arrivals_and_withdrawals(self):
        offsets = tuple(i // 2 * 3_000_000 for i in range(len(self.requests)))
        cases = ((V5_ARMS, CONFIG, cpu_shared_pool), (DELTACACHE_ARMS, dict(CONFIG, coordinator='deltacache'), cpu_deltacache_pool))
        for (arms, config, make), aborted in ((case, a) for case in cases for a in (frozenset(), frozenset({1, 4}))):
            with self.subTest(coordinator=config['coordinator'], aborted=sorted(aborted)), \
                    tempfile.TemporaryDirectory() as tmp:
                clock = TickClock()
                rows = runner.run_episode(Path(tmp), arms=arms, config=config, original=self.original,
                    optimized=self.optimized, parent=self.parent, requests=self.requests, query_steps=self.queries,
                    offsets=offsets, aborted=aborted, pool=make(self.original, 4), order_seed=1,
                    row_fields=dict(episode=0), clock_ns=clock, sleep=clock.sleep)
                self.assertEqual(sorted(r['arm'] for r in rows), sorted(arms))
                for row in rows:
                    self.assertEqual(row['committed'], len(self.requests) - len(aborted))
                    self.assertEqual(row['withdrawn'], len(aborted))
                    self.assertGreaterEqual(row['query_latency_p50_seconds'], 0)
                    self.assertGreaterEqual(row['query_latency_p99_seconds'], row['query_latency_p50_seconds'])
                    if row['driver'] == 'pipe':
                        self.assertIsNotNone(row['commit_latency_p95_seconds'])
                        self.assertLessEqual(row['max_arrived_uncommitted'], len(self.requests))

    def test_merged_deletion_matches_fresh_at_batch_ends_with_fewer_retrains(self):
        offsets = tuple(i // 3 * 2_000_000 for i in range(len(self.requests)))
        arms = ('merged_deletion_w4', 'merged_deletion_all', 'parallel_reference_w4')
        for coordinator, make in (('base', cpu_shared_pool), ('deltacache', cpu_deltacache_pool)):
            for timed_offsets in (offsets, None):
                with self.subTest(coordinator=coordinator, arrivals=timed_offsets is not None), \
                        tempfile.TemporaryDirectory() as tmp:
                    clock = TickClock()
                    rows = runner.run_episode(Path(tmp), arms=arms, config=dict(CONFIG, coordinator=coordinator),
                        original=self.original, optimized=self.optimized, parent=self.parent, requests=self.requests,
                        query_steps=self.queries, offsets=timed_offsets, aborted=frozenset(),
                        pool=make(self.original, 4), order_seed=0, row_fields=dict(episode=0),
                        clock_ns=clock, sleep=clock.sleep)
                    by_arm = {r['arm']: r for r in rows}
                    for name in arms[:2]:
                        row = by_arm[name]
                        if timed_offsets is not None:  # latency rows exist only with arrivals
                            self.assertEqual(row['committed'], len(self.requests))
                        self.assertEqual(row['skipped_intermediate_states'] + row['batches'], len(self.requests))
                        self.assertEqual(row['prefix_exact_steps'], row['batches'])
                        self.assertLess(row['retrains'], len(self.requests))
                    self.assertLessEqual(by_arm['merged_deletion_all']['batches'], by_arm['merged_deletion_w4']['batches'])
                    if timed_offsets is None:  # offline: every request is visible, so 'all' is one batch
                        self.assertEqual(by_arm['merged_deletion_all']['batches'], 1)
        with self.assertRaises(ValueError):
            runner.run_arm('merged_deletion_w4', CONFIG, self.original, self.optimized, self.parent, self.requests,
                           self.queries, cpu_shared_pool(self.original, 4), aborted=frozenset({1}))

    def test_latency_summary_uses_committed_requests_only(self):
        timeline = [dict(step=0, withdrawn=False, arrival_ns=0, queue_wait_ns=0, commit_latency_ns=10,
                         query_latency_ns=20, query_complete_ns=20, arrived_uncommitted_after_query=1),
                    dict(step=1, withdrawn=True, arrival_ns=5),
                    dict(step=2, withdrawn=False, arrival_ns=10, queue_wait_ns=5, commit_latency_ns=30,
                         query_latency_ns=40, query_complete_ns=50, arrived_uncommitted_after_query=0)]
        summary = runner.latency_summary(dict(timeline=timeline, elapsed_ns=100))
        self.assertEqual(summary['committed'], 2)
        self.assertAlmostEqual(summary['query_latency_p50_seconds'], 30e-9)
        self.assertEqual(summary['max_arrived_uncommitted'], 1)
        self.assertAlmostEqual(summary['drain_after_last_arrival_seconds'], 40e-9)


if __name__ == '__main__':
    unittest.main()
