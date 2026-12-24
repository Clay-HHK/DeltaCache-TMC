"""Every coordinator and worker fast path returns exactly the values of the code it replaces."""
import unittest
from dataclasses import fields, replace
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_pool
from deltacache.execution import sliding_window_driver as runner
from deltacache.execution import withdrawal
from deltacache.execution import coordinator_base as c1
from deltacache.execution import deltacache_coordinator as deltacache
from deltacache.execution import build_worker
from deltacache.core.adapter import D3ProtocolError
from deltacache.core.cold_prefix import tensor_digest
from deltacache.state.backends.common import train_model
from tests.test_coordinator_base import same
from tests.test_sliding_window_driver import pipeline_pool
from tests.test_visible_window_driver import CPUConnection, reverse_ready

torch = native.torch


class DELTACACHECPUConnection(CPUConnection):
    """CPU stand-in for build_worker.worker_main: deltacache_compact uses the same prepare/build functions."""

    def send(self, message):
        operation, payload = message
        if operation == 'load':
            context, view, mode, requests = native.pickle.loads(payload)
            if mode not in build_worker.DELTACACHE_MODES:
                return super().send(message)
            if self.messages:
                raise AssertionError('Overwrote unread worker messages')
            self.context, self.mode, self.requests = context, mode, requests
            build_worker.prepare_deltacache(self.backend, requests)
            self.view = native.unpack_cold_view(self.backend, view)
            self.messages.append(('loaded', 1))
        elif operation == 'go' and self.mode in build_worker.DELTACACHE_MODES:
            build = build_worker.build_deltacache if self.mode == build_worker.DELTACACHE_MODE else native.build_cold_prefix_candidate
            for request in self.requests:
                self.builds.append(request.step)
                packed = native.pickle.dumps(build(self.backend, self.context, self.view, request))
                self.messages.append(('result', request.step, packed, dict(step=request.step, compute_ns=1,
                    result_bytes=len(packed), device='cpu', peak_allocated_bytes=0)))
        else:
            super().send(message)


def deltacache_pool(backend, workers):
    pool = pipeline_pool(backend, workers)
    pool.workers = [(None, DELTACACHECPUConnection(backend, pool.builds)) for _ in range(workers)]
    return pool


class CoordinatorDeltaCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='deltacache-cpu', seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(config, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(native.common.requests_for(cls.parent, 'interleaved_same_owner'))
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:4].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)

    def setUp(self):
        for module in [native.pilot, sliding_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def test_identity_digests_match_exact_digests_and_catch_writes(self):
        digests = deltacache.DeltaCacheTensorDigests()
        tensor = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        first = digests.digest('x', tensor)
        self.assertEqual(first, tensor_digest(tensor))
        self.assertEqual(digests.digest('x', tensor), first)
        self.assertEqual(digests.identity_hits, 1)
        tensor.add_(1)  # version bump: identity path must not answer
        self.assertEqual(digests.digest('x', tensor), tensor_digest(tensor))
        digests.verify_bytes('x', tensor)  # unchanged bytes pass the fold-time check

    def test_verify_bytes_fails_closed_on_untracked_write(self):
        digests = deltacache.DeltaCacheTensorDigests()
        tensor = torch.ones(8)
        digests.digest('y', tensor)
        tensor.numpy()[3] = 7.0
        self.assertEqual(digests.digest('y', tensor), digests.identity['y'][3])  # identity still answers
        with self.assertRaises(D3ProtocolError):
            digests.verify_bytes('y', tensor)

    def test_lazy_output_matches_base_output(self):
        c1.install(self.optimized, self.original)
        fast = self.optimized._owner_prediction_cache
        state = self.parent
        expected = [fast.output(state)]
        deltacache.install(self.optimized, self.original)
        lazy = self.optimized._owner_prediction_cache
        actual = [lazy.output(state)]
        for want, got in zip(expected, actual):
            self.assertIsInstance(got, deltacache.LazyParameterOutput)
            self.assertEqual(want.probabilities.tobytes(), got.probabilities.tobytes())
            self.assertEqual(want.eval_mask.tobytes(), got.eval_mask.tobytes())
            self.assertEqual(want.accuracy, got.accuracy)
            self.assertEqual(want.parameters.tobytes(), got.parameters.tobytes())

    def test_deltacache_pack_equals_base_pack(self):
        service = c1.base_service_class(withdrawal.WithdrawalColdPrefix)(
            self.optimized, validator='owner_scope', auto_publish_query_cache=False)
        state = service.initial_state(self.parent, dataset_sha256=self.parent.data._e1_dataset_sha256)
        view = service.logical_state_view(state)
        views, _ = c1.project_views(service, view, self.requests[:4])
        c1.install(self.optimized, self.original)
        expected = [c1.fast_pack_cold_view(self.original, item) for item in views]
        deltacache.install(self.optimized, self.original)
        actual = [deltacache.deltacache_pack_cold_view(self.original, item) for item in views]
        for want, got in zip(expected, actual):
            for field in fields(want):
                self.assertTrue(same(getattr(want, field.name), getattr(got, field.name)), field.name)

    def test_cached_norm_training_is_bit_identical_and_leaves_no_cache(self):
        state = self.parent
        owner = 0
        data = self.original._shard_data(state.data, state.shard_assignment, owner)
        kwargs = dict(device=torch.device('cpu'), seed=7, epochs=5, hidden_channels=8, dropout=0.5)
        eager = train_model(data, data.train_mask, **kwargs)
        cached = build_worker.train_model_cached_norm(data, data.train_mask, **kwargs)
        self.assertTrue(same(eager.state_dict(), cached.state_dict()))
        for module in cached.modules():
            if hasattr(module, '_cached_edge_index'):
                self.assertFalse(module.cached)
                self.assertIsNone(module._cached_edge_index)

    def test_deltacache_pipelined_runs_equal_base_runs_and_fresh(self):
        for aborted in (frozenset(), frozenset({1})):
            committed, queries = withdrawal.committed_stream(self.requests, self.queries, aborted)
            gold = native.pilot.execute(self.original, self.parent, committed, queries, 'fresh', None, reference=[])
            reference = [r['observed'] for r in gold['prefixes']]
            for validator in ('prefix', 'owner_scope'):
                for window, workers in ((1, 1), (4, 4), (8, 2)):
                    with self.subTest(aborted=sorted(aborted), validator=validator, window=window, workers=workers):
                        runs = {}
                        for coordinator, make in (('pipeline', pipeline_pool), ('deltacache', deltacache_pool), ('deltacache_no_norm_cache', deltacache_pool)):
                            runs[coordinator] = runner.execute(self.optimized, self.parent, self.requests,
                                self.queries, 'method', make(self.original, workers), window=window,
                                validator=validator, aborted=aborted, coordinator=coordinator, reference=reference)
                        for name in ('deltacache', 'deltacache_no_norm_cache'):
                            self.assertEqual(runs[name]['final_state'], gold['final_state'])
                            self.assertEqual(runs[name]['output_hashes'], runs['pipeline']['output_hashes'])
                        self.assertGreater(runs['deltacache']['folds'], 0)
                        for key in ('constructed', 'realized_reuse', 'invalidated_candidates',
                                    'superseded_candidates', 'cancelled_candidates', 'folds'):
                            self.assertEqual(runs['deltacache'][key], runs['pipeline'][key], key)
        with self.assertRaises(ValueError):
            runner.execute(self.original, self.parent, self.requests, self.queries, 'legacy_parallel',
                           pipeline_pool(self.original, 2), coordinator='deltacache')


if __name__ == '__main__':
    unittest.main()
