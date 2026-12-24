"""CPU protocol checks for pre-commit withdrawal with real training and fresh parity."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from deltacache.execution import withdrawal as runner
from tests.test_visible_window_driver import cpu_pool, reverse_ready


def expected_invalid(backend, parent, requests, aborted, window, rule):
    """Later committed requests in the same visible window as an earlier withdrawal."""
    invalid = 0
    for start in range(0, len(requests), window):
        dead = []
        for request in requests[start:start + window]:
            owner = backend.owner_shard(parent, request.target_node)
            if request.step in aborted:
                dead.append(owner)
            elif dead and (rule == 'prefix' or owner in dead):
                invalid += 1
    return invalid


class WithdrawalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='withdrawal-cpu', seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(config, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(native.common.requests_for(cls.parent, 'interleaved_same_owner'))[:8]
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:4].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)

    def setUp(self):
        for module in [native.pilot, launch_ready_pool, visible_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def gold(self, aborted):
        committed, queries = runner.committed_stream(self.requests, self.queries, aborted)
        return native.pilot.execute(self.original, self.parent, committed, queries, 'fresh', None, reference=[])

    def run_arm(self, arm, validator, aborted, window, reference):
        pool = cpu_pool(self.original, 4)
        backend = self.original if arm == 'legacy_parallel' else self.optimized
        return runner.execute(backend, self.parent, self.requests, self.queries, arm, pool,
            aborted=aborted, window=window, validator=validator, reference=reference), pool

    def test_withdrawal_matches_fresh_and_counts_waste_exactly(self):
        owners = [self.original.owner_shard(self.parent, r.target_node) for r in self.requests]
        self.assertLess(len(set(owners)), len(owners), 'Stream must contain same-owner repeats')
        for aborted in (frozenset(), frozenset({1}), frozenset({0, 5})):
            gold = self.gold(aborted)
            reference = [row['observed'] for row in gold['prefixes']]
            for window in (1, 2, 4, 8):
                for arm, validator, rule in [('legacy_parallel', 'prefix', 'owner'),
                                             ('method', 'prefix', 'prefix'), ('method', 'owner_scope', 'owner')]:
                    with self.subTest(aborted=sorted(aborted), window=window, arm=arm, validator=validator):
                        actual, pool = self.run_arm(arm, validator, aborted, window, reference)
                        self.assertEqual(actual['final_state'], gold['final_state'])
                        self.assertEqual([dict(output=h['output'], queries=h['queries']) for h in actual['output_hashes']],
                                         [dict(output=r['observed']['output'], queries=r['observed']['queries'])
                                          for r in gold['prefixes']])
                        self.assertEqual(len(actual['prefixes']), len(self.requests) - len(aborted))
                        self.assertEqual(actual['constructed'], len(self.requests))
                        self.assertEqual(actual['cancelled_candidates'], len(aborted))
                        invalid = expected_invalid(self.original, self.parent, self.requests, aborted, window, rule)
                        self.assertEqual(actual['invalidated_candidates'], invalid)
                        self.assertEqual(actual['realized_reuse'], len(self.requests) - len(aborted) - invalid)
                        self.assertEqual(actual['worker_rows'], len(self.requests))
                        # CPU fixture reports 1 ns per build: waste equals wasted candidate count.
                        self.assertAlmostEqual(actual['wasted_worker_seconds'], (invalid + len(aborted)) / 1e9)
                        self.assertFalse(pool.pending or pool.cache)
                        if not aborted:
                            self.assertEqual(actual['wasted_worker_seconds'], 0)

    def test_owner_scope_never_wastes_more_than_prefix(self):
        aborted = frozenset({0, 5})
        for window in (2, 4, 8):
            counts = {v: expected_invalid(self.original, self.parent, self.requests, aborted, window,
                                          'prefix' if v == 'prefix' else 'owner') for v in ('prefix', 'owner_scope')}
            self.assertLessEqual(counts['owner_scope'], counts['prefix'])
        self.assertGreater(expected_invalid(self.original, self.parent, self.requests, aborted, 8, 'prefix'),
                           expected_invalid(self.original, self.parent, self.requests, aborted, 8, 'owner'))

    def test_withdrawal_schedule_is_seeded_nested_and_arm_free(self):
        label = 'pubmed/41169/uniform/episode0'
        self.assertEqual(runner.withdrawn(label, 64, .1), runner.withdrawn(label, 64, .1))
        small, large = runner.withdrawn(label, 256, .05), runner.withdrawn(label, 256, .2)
        self.assertLessEqual(small, large)
        self.assertEqual(runner.withdrawn(label, 64, 0), frozenset())
        self.assertTrue(20 <= len(runner.withdrawn(label, 256, .2)) <= 80)
        with self.assertRaises(ValueError):
            runner.withdrawn(label, 8, 1)

    def test_tampered_candidate_is_protocol_error_not_invalid(self):
        pool = cpu_pool(self.original, 4)
        service = runner.WithdrawalColdPrefix(self.optimized, validator='owner_scope', auto_publish_query_cache=False)
        state = service.initial_state(self.parent, dataset_sha256=self.parent.data._e1_dataset_sha256)
        request = self.requests[0]
        views = service.prepare_visible_batch(state, (request,), window=1)
        pool.start_prepared(native.ColdPrefixContext.from_state(state), views, (request,), 'native_compact')
        candidate = pool.get(request.step)
        bad = replace(candidate, model_payload=candidate.model_payload[:-1] + b'\x00')
        with self.assertRaises(runner.cp.D3ProtocolError):
            service.route_prefix_candidate(state, request, bad)

    def test_rejects_baseline_validator_and_all_withdrawn(self):
        pool = cpu_pool(self.original, 4)
        with self.assertRaises(ValueError):
            runner.execute(self.original, self.parent, self.requests, self.queries, 'legacy_parallel', pool,
                           validator='owner_scope')
        with self.assertRaises(ValueError):
            runner.execute(self.optimized, self.parent, self.requests, self.queries, 'method', pool,
                           aborted=frozenset(range(len(self.requests))))


if __name__ == '__main__':
    unittest.main()
