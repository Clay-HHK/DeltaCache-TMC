"""CPU checks for the pipelined sliding-window driver: real training, fresh parity."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_pool
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from deltacache.execution import sliding_window_driver as runner
from deltacache.execution import withdrawal
from deltacache.execution import visible_window_driver
from tests.test_visible_window_driver import CPUConnection, cpu_pool, reverse_ready

CONFIGS = [('legacy_parallel', 'prefix'), ('method', 'prefix'), ('method', 'owner_scope'), ('method', 'counter')]


def pipeline_pool(backend, workers):
    pool = sliding_window_pool.PipelinePool.__new__(sliding_window_pool.PipelinePool)
    pool.transport_backend = backend
    pool.builds = []
    pool.workers = [(None, CPUConnection(backend, pool.builds)) for _ in range(workers)]
    pool.pending, pool.cache, pool.rows, pool.busy = set(), {}, [], {}
    pool.transferred_bytes = 0
    return pool


class TickClock:
    """Every reading advances 1 ns, so event order is visible in timestamps."""
    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 1
        return self.now

    def sleep(self, seconds):
        self.now += max(1, round(seconds * 1e9))


class PipelinedExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='pipelined-cpu', seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(config, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(native.common.requests_for(cls.parent, 'interleaved_same_owner'))[:9]
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:4].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)
        cls.golds = {}

    def setUp(self):
        for module in [native.pilot, launch_ready_pool, visible_window_pool, sliding_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def gold(self, aborted=frozenset()):
        if aborted not in self.golds:
            committed, queries = withdrawal.committed_stream(self.requests, self.queries, aborted)
            self.golds[aborted] = native.pilot.execute(self.original, self.parent, committed, queries,
                                                       'fresh', None, reference=[])
        return self.golds[aborted]

    def run_arm(self, arm, validator, workers=4, **kwargs):
        pool = pipeline_pool(self.original, workers)
        backend = self.original if arm == 'legacy_parallel' else self.optimized
        result = runner.execute(backend, self.parent, self.requests, self.queries, arm, pool,
                                validator=validator, **kwargs)
        return result, pool

    def assert_parity(self, result, gold):
        self.assertEqual(result['final_state'], gold['final_state'])
        self.assertEqual(result['output_hashes'], [dict(output=r['observed']['output'],
                         queries=r['observed']['queries']) for r in gold['prefixes']])

    def assert_accounting(self, result, aborted):
        self.assertEqual(result['realized_reuse'] + result['invalidated_candidates'], len(self.requests) - len(aborted))
        self.assertEqual(result['committed'], len(self.requests) - len(aborted))
        self.assertEqual(result['constructed'], result['worker_rows'])
        self.assertEqual(result['constructed'], result['realized_reuse'] + result['invalidated_candidates']
                         + result['superseded_candidates'] + result['cancelled_candidates'])
        wasted = result['invalidated_candidates'] + result['superseded_candidates'] + result['cancelled_candidates']
        # The CPU fixture reports 1 ns per build.
        self.assertAlmostEqual(result['wasted_worker_seconds'], wasted / 1e9)
        self.assertLessEqual(result['cancelled_candidates'], len(aborted))

    def test_offline_all_windows_and_workers_match_fresh_without_waste(self):
        gold = self.gold()
        reference = [r['observed'] for r in gold['prefixes']]
        for window in runner.WINDOWS:
            for workers in (1, 2, 4):
                for arm, validator in CONFIGS:
                    with self.subTest(window=window, workers=workers, arm=arm, validator=validator):
                        result, pool = self.run_arm(arm, validator, workers, window=window, reference=reference)
                        self.assert_parity(result, gold)
                        self.assert_accounting(result, frozenset())
                        self.assertEqual(result['realized_reuse'], len(self.requests))
                        self.assertEqual(result['constructed'], len(self.requests))
                        self.assertEqual(result['wasted_worker_seconds'], 0)
                        self.assertEqual(result['max_visible'], min(window, len(self.requests)))
                        self.assertEqual(sorted(pool.builds), list(range(len(self.requests))))
                        self.assertFalse(pool.busy)
                        self.assertEqual(result['folds'], 2 if arm == 'method' else 0)

    def test_timed_mode_hashes_equal_audit_and_batch_driver(self):
        gold = self.gold()
        for arm, validator in CONFIGS:
            with self.subTest(arm=arm, validator=validator):
                timed, _ = self.run_arm(arm, validator, window=4)
                self.assert_parity(timed, gold)
                backend = self.original if arm == 'legacy_parallel' else self.optimized
                batch = visible_window_driver.execute(backend, self.parent, self.requests, self.queries, arm,
                    cpu_pool(self.original, 4), window=4, method='no_new')
                self.assertEqual(timed['final_state'], batch['final_state'])
                self.assertEqual(timed['output_hashes'], batch['output_hashes'])

    def test_withdrawals_match_committed_fresh_with_exact_waste_accounting(self):
        for aborted in (frozenset({1}), frozenset({0, 5}), frozenset({2, 3, 7})):
            gold = self.gold(aborted)
            reference = [r['observed'] for r in gold['prefixes']]
            for window in (2, 4, 8):
                superseded = {}
                for arm, validator in CONFIGS:
                    for repair in (True, False):
                        with self.subTest(aborted=sorted(aborted), window=window, arm=arm,
                                          validator=validator, repair=repair):
                            result, pool = self.run_arm(arm, validator, window=window, aborted=aborted,
                                                        repair=repair, reference=reference)
                            self.assert_parity(result, gold)
                            self.assert_accounting(result, aborted)
                            self.assertFalse(pool.busy)
                            if repair:
                                # Plan-time keys predict the plain validators exactly.
                                self.assertEqual(result['invalidated_candidates'], 0)
                            else:
                                self.assertEqual(result['superseded_candidates'], 0)
                            superseded[(arm, validator, repair)] = (result['superseded_candidates']
                                                                    + result['invalidated_candidates'])
                self.assertLessEqual(superseded[('method', 'owner_scope', True)],
                                     superseded[('method', 'prefix', True)])
                self.assertLessEqual(superseded[('method', 'owner_scope', False)],
                                     superseded[('method', 'prefix', False)])
                # On the plain backend the counter decides exactly like owner_scope.
                for repair in (True, False):
                    self.assertEqual(superseded[('method', 'counter', repair)],
                                     superseded[('method', 'owner_scope', repair)])

    def test_slot_refills_after_head_commit_not_after_window_drain(self):
        clock = TickClock()
        arrivals = (0,) * len(self.requests)
        result, _ = self.run_arm('method', 'prefix', workers=1, window=2, arrival_offsets_ns=arrivals,
                                 clock_ns=clock, sleep=clock.sleep)
        rows = {r['step']: r for r in result['timeline']}
        # Request 2 enters when request 0 commits, before request 1 commits.
        self.assertGreater(rows[2]['admitted_ns'], rows[0]['commit_output_ready_ns'])
        self.assertLess(rows[2]['admitted_ns'], rows[1]['commit_output_ready_ns'])
        self.assertEqual(result['max_visible'], 2)

    def test_exogenous_arrivals_are_never_exposed_early(self):
        arrivals = tuple(i // 3 * 5_000_000 for i in range(len(self.requests)))
        gold = self.gold()
        for arm, validator in CONFIGS:
            for window in (1, 4, 16):
                with self.subTest(arm=arm, validator=validator, window=window):
                    clock = TickClock()
                    result, _ = self.run_arm(arm, validator, workers=2, window=window,
                                             arrival_offsets_ns=arrivals, clock_ns=clock, sleep=clock.sleep)
                    self.assert_parity(result, gold)
                    for row in result['timeline']:
                        self.assertGreaterEqual(row['admitted_ns'], row['arrival_ns'])
                        self.assertGreaterEqual(row['query_latency_ns'], row['commit_latency_ns'])
                        self.assertGreaterEqual(row['commit_latency_ns'], 0)
                    self.assertLessEqual(result['max_visible'], min(window, 3))
                    self.assertTrue(any(p['phase'] == 'idle_for_arrival' for p in result['phases']))

    def test_invalid_configurations_fail_closed(self):
        pool = pipeline_pool(self.original, 2)
        bad = [dict(arm='legacy_parallel', validator='owner_scope'), dict(arm='method', window=3),
               dict(arm='method', window=True), dict(arm='method', aborted=frozenset(range(len(self.requests)))),
               dict(arm='method', aborted=frozenset({99})), dict(arm='method', validator='version'),
               dict(arm='legacy_parallel', validator='counter'), dict(arm='method', same_owner='serial'),
               dict(arm='legacy_parallel', same_owner='chain')]
        for kwargs in bad:
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                arm = kwargs.pop('arm')
                backend = self.original if arm == 'legacy_parallel' else self.optimized
                with self.assertRaises(ValueError):
                    runner.execute(backend, self.parent, self.requests, self.queries, arm, pool, **kwargs)
        with self.assertRaises(ValueError):
            runner.execute(self.original, self.parent, self.requests, self.queries, 'method', pool)
        pool.busy = {pool.workers[0][1]: {}}
        with self.assertRaises(ValueError):
            runner.execute(self.optimized, self.parent, self.requests, self.queries, 'method', pool)

    def test_same_owner_modes_match_fresh_and_respect_their_dependency_rule(self):
        owners = [self.original.owner_shard(self.parent, r.target_node) for r in self.requests]
        previous = {j: max((i for i in range(j) if owners[i] == owners[j]), default=None)
                    for j in range(len(self.requests))}
        self.assertTrue(any(i is not None for i in previous.values()), 'Stream needs same-owner repeats')
        gold = self.gold()
        reference = [r['observed'] for r in gold['prefixes']]
        for mode in ('parallel', 'chain', 'commit'):
            for window in (2, 4, 8):
                for workers in (1, 4):
                    with self.subTest(mode=mode, window=window, workers=workers):
                        clock = TickClock()
                        result, pool = self.run_arm('method', 'prefix', workers, window=window, same_owner=mode,
                                                    reference=reference, clock_ns=clock, sleep=clock.sleep)
                        self.assert_parity(result, gold)
                        self.assertEqual(result['constructed'], len(self.requests))
                        self.assertEqual(result['wasted_worker_seconds'], 0)
                        rows = {r['step']: r for r in result['timeline']}
                        early = False
                        for j, i in previous.items():
                            if i is None:
                                continue
                            if mode == 'commit':
                                self.assertGreater(rows[j]['dispatched_ns'], rows[i]['commit_output_ready_ns'])
                            elif mode == 'chain':
                                self.assertGreater(rows[j]['dispatched_ns'], rows[i]['candidate_received_ns'])
                            early |= rows[j]['dispatched_ns'] < rows[i]['candidate_received_ns']
                        if mode == 'parallel' and window >= 4 and workers == 4:
                            self.assertTrue(early, 'The method must build some same-owner request speculatively')
        aborted = frozenset({1})
        gold = self.gold(aborted)
        reference = [r['observed'] for r in gold['prefixes']]
        for mode in ('chain', 'commit'):
            with self.subTest(mode=mode, aborted=1):
                result, _ = self.run_arm('method', 'owner_scope', window=4, same_owner=mode,
                                         aborted=aborted, reference=reference)
                self.assert_parity(result, gold)
                self.assert_accounting(result, aborted)

    def test_wrong_step_result_is_rejected(self):
        pool = pipeline_pool(self.original, 1)
        pool.reset_run()
        connection = pool.idle[0]
        snapshot = native.pilot._cpu_transfer_snapshot(None, self.parent)
        pool.submit(connection, (*snapshot, 'parallel', [self.requests[0]]), ['token'])
        message = connection.messages[1]
        connection.messages[1] = (message[0], 5, *message[2:])
        with self.assertRaisesRegex(RuntimeError, 'wrong-worker'):
            pool.poll(0)


class StagedConnection:
    """Each wait() releases the next batch of messages."""
    def __init__(self, stages):
        self.stages, self.ready = list(stages), []

    def release(self):
        if self.stages:
            self.ready.extend(self.stages.pop(0))

    def poll(self, timeout=0):
        return bool(self.ready)

    def recv(self):
        return self.ready.pop(0)


class DrainTests(unittest.TestCase):
    def drain_with(self, connection, clock):
        pool = sliding_window_pool.PipelinePool.__new__(sliding_window_pool.PipelinePool)
        pool.rows, pool.busy = [], {connection: dict(items=['build'], steps=[3], received=0)}

        def fake_wait(connections, timeout):
            clock[0] += timeout if not connection.stages else 0.01
            connection.release()
            return [connection] if connection.ready else []
        with patch.object(sliding_window_pool, 'wait', fake_wait), \
                patch.object(sliding_window_pool, 'monotonic', lambda: clock[0]):
            return pool.drain()

    def test_loaded_acknowledgement_is_not_a_timeout(self):
        connection = StagedConnection([[('loaded',)], [('result', 3, 'payload', 'row')]])
        self.assertEqual(self.drain_with(connection, [0.0]), [('build', 'payload', 'row')])

    def test_silent_worker_still_times_out(self):
        connection = StagedConnection([[('loaded',)]])
        with self.assertRaisesRegex(TimeoutError, '300 seconds'):
            self.drain_with(connection, [0.0])


if __name__ == '__main__':
    unittest.main()
