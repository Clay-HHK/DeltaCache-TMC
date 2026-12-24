"""Fresh-trajectory and disabled-module checks for method ablations."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from deltacache.execution import window_variants as runner


class InlinePool:
    """CPU semantics only; actual worker transport gets a separate GPU smoke."""
    def __init__(self, backend):
        self.transport_backend = backend
        self.pending, self.cache, self.rows = set(), {}, []
        self.transferred_bytes = 0
        self.eager_start = False

    def start_prepared(self, context, views, requests, mode):
        self.pending = {r.step for r in requests}
        with runner.digest_policy(mode != 'native_no_resident'):
            for view, request in zip(views, requests):
                if request.step < 4:
                    self.transport_backend._cold_tensor_digests = None
                if mode == 'native_compact':
                    view = runner.native.unpack_cold_view(self.transport_backend,
                        runner.native.pack_cold_view(self.transport_backend, view))
                if mode.startswith('native'):
                    result = runner.native.build_cold_prefix_candidate(
                        self.transport_backend, context, view, request)
                else:
                    service = runner.pilot.GraphAwareDeltaCache(self.transport_backend,
                        auto_publish_query_cache=False)
                    result = service._build_candidate_from_view(context, request, view)
                self.cache[request.step] = result

    def get(self, step):
        self.pending.remove(step)
        return self.cache.pop(step)


class MethodAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner.common.torch.set_num_threads(2)
        cls.data = runner.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        cls.config = runner.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='r2-ablation', seed=41169, device='cpu', num_shards=4,
            shard_epochs=2, hidden_channels=8)
        cls.original = runner.common.PlainGraphEraserAdapter(cls.config, cls.data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(runner.common.requests_for(cls.parent, 'interleaved_same_owner'))
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:3].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)
        cls.oracle = runner.pilot.execute(cls.original, cls.parent, cls.requests,
            cls.queries, 'fresh', None, reference=[])
        cls.reference = [r['observed'] for r in cls.oracle['prefixes']]

    def backend(self, arm):
        return runner.common.PlainGraphEraserAdapter(replace(self.config,
            reuse_owner_predictions=runner.OPTIONS[arm].prediction), self.data)

    def test_all_arms_match_fresh_and_disabled_caches_are_absent(self):
        for arm in runner.ARMS:
            with self.subTest(arm=arm):
                backend = self.backend(arm)
                pool = InlinePool(self.original)
                with patch.object(backend, '_functional_model_output',
                                  wraps=backend._functional_model_output) as inference:
                    actual = runner.execute(backend, self.parent, self.requests,
                        self.queries, arm, pool, self.reference)
                measured_model_calls = inference.call_count
                self.assertEqual(actual['final_state'], self.oracle['final_state'])
                self.assertEqual(actual['output_hashes'], self.oracle['output_hashes'])
                self.assertEqual(len(actual['prefixes']), len(self.requests))
                self.assertEqual(actual['folds'], len(self.requests) // 4)
                self.assertFalse(pool.pending or pool.cache)
                if arm == 'no_prediction':
                    self.assertEqual(actual['prediction_cache_bytes'], 0)
                    self.assertIsNone(backend._owner_prediction_cache)
                    self.assertEqual(actual['model_evaluations'],
                        (len(self.requests) + 1) * backend.active_shard_count)
                    self.assertEqual(actual['model_evaluations'], measured_model_calls)
                if arm == 'no_resident':
                    self.assertEqual(actual['digest_cache_hits'], 0)
                    self.assertEqual(actual['digest_snapshot_bytes'], 0)
                    self.assertGreater(actual['digest_cache_misses'], 0)
                if arm == 'no_prefix':
                    self.assertGreater(actual['fresh_direct'], 0)
                    self.assertEqual(actual['built'] + actual['fresh_direct'], len(self.requests))
                    self.assertEqual(actual['candidate'], actual['built'])

    def test_full_and_no_new_match_existing_runner(self):
        from deltacache.execution.window_driver import execute as previous_execute
        for arm, prior in [('full', 'transactional'), ('no_new', 'v4b')]:
            actual = runner.execute(self.backend(arm), self.parent, self.requests,
                self.queries, arm, InlinePool(self.original), self.reference)
            expected = previous_execute(self.backend(arm), self.parent, self.requests,
                self.queries, prior, InlinePool(self.original), self.reference)
            for field in ['final_state', 'output_hashes', 'model_evaluations']:
                self.assertEqual(actual[field], expected[field])

    def test_digest_policy_restores_after_error_and_rehashes_mutation(self):
        from deltacache.core import cold_prefix, compact_prefix
        original = (cold_prefix.backend_digests, compact_prefix.backend_digests)
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with runner.digest_policy(False):
                backend = self.backend('no_resident')
                cache = cold_prefix.backend_digests(backend)
                x = self.data.x.clone()
                before = cache.digest('x', x)
                x.numpy()[0, 0] += 1
                self.assertNotEqual(before, cache.digest('x', x))
                self.assertEqual(cache.hits, 0)
                raise RuntimeError('deliberate')
        self.assertEqual((cold_prefix.backend_digests, compact_prefix.backend_digests), original)

    def test_rejects_wrong_prediction_setting_and_partial_fixed_window(self):
        with self.assertRaises(ValueError):
            runner.execute(self.original, self.parent, self.requests, self.queries,
                'full', InlinePool(self.original))
        with self.assertRaises(ValueError):
            runner.execute(self.backend('full'), self.parent, self.requests[:3],
                self.queries, 'full', InlinePool(self.original))


if __name__ == '__main__':
    unittest.main()
