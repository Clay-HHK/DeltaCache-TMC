"""C1 equivalence: every fast path returns the values of the code it replaces."""
import unittest
from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_pool
from deltacache.execution import sliding_window_driver as runner
from deltacache.execution import withdrawal
from deltacache.execution import coordinator_base as c1
from deltacache.core import canonical
from deltacache.core.cold_prefix import tensor_digest
from deltacache.core.compact_prefix import pack_cold_view
from deltacache.core.content_cache import ExactTensorDigests
from deltacache.core.prediction_reuse import ExactOwnerPredictionCache
from deltacache.state.backends.grapheraser import exact_shard_data
from deltacache.state.graph_ops import delete_node
from tests.test_sliding_window_driver import pipeline_pool
from tests.test_visible_window_driver import reverse_ready

torch = native.torch


def same(left, right) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and left.shape == right.shape and c1.equal_bytes(c1._bytes(left), c1._bytes(right)))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(map(same, left, right))
    return left == right


class CoordinatorC1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='c1-cpu', seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(config, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(native.common.requests_for(cls.parent, 'interleaved_same_owner'))
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:4].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)
        states = [cls.original.clone_state(cls.parent)]
        for request in cls.requests:
            states.append(cls.original.fresh_unlearn(states[-1], request).next_state)
        cls.states = states

    def setUp(self):
        for module in [native.pilot, sliding_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def test_equal_bytes_and_fast_digests_match_exact_digests(self):
        generator = torch.Generator().manual_seed(7)
        tensors = [torch.randn(13, 7, generator=generator), torch.arange(11, dtype=torch.int64),
                   torch.tensor([True, False, True]), torch.zeros(5, dtype=torch.uint8), torch.randn(0)]
        fast, exact = c1.FastExactTensorDigests(), ExactTensorDigests()
        for i, tensor in enumerate(tensors):
            for _ in range(2):
                self.assertEqual(fast.digest(i, tensor), exact.digest(i, tensor))
                self.assertEqual(fast.digest(i, tensor), tensor_digest(tensor))
        self.assertGreater(fast.hits, 0)
        signed = torch.zeros(9)
        before = fast.digest('signed', signed)
        signed[8] = -0.0
        self.assertNotEqual(fast.digest('signed', signed), before)
        self.assertEqual(fast.digest('signed', signed), tensor_digest(signed))
        a = np.arange(17, dtype=np.uint8)
        b = a.copy()
        self.assertTrue(c1.equal_bytes(a, b))
        b[16] ^= 1
        self.assertFalse(c1.equal_bytes(a, b))
        self.assertFalse(c1.equal_bytes(a, a[:16]))

    def test_fast_affected_nodes_match_canonical_for_every_owner_and_target(self):
        compared = 0
        for state in self.states[:4]:
            assignment = state.shard_assignment
            for owner in range(self.original.active_shard_count):
                shard = exact_shard_data(state.data, assignment, owner)
                edges = shard.edge_index.detach().cpu().to(torch.int64)
                allowed = (assignment == owner) | state.data.test_mask.detach().cpu()
                targets = ((assignment == owner) & state.data.train_mask).nonzero(as_tuple=True)[0].tolist()
                for target in targets:
                    expected = canonical.canonical_affected_nodes(edges, target_node=target, allowed_nodes=allowed)
                    self.assertEqual(c1.fast_affected_nodes(edges, target_node=target, allowed_nodes=allowed), expected)
                    as_ids = allowed.nonzero(as_tuple=True)[0]
                    self.assertEqual(c1.fast_affected_nodes(edges, target_node=target, allowed_nodes=as_ids), expected)
                    self.assertEqual(c1.fast_affected_nodes(edges, target_node=target),
                                     canonical.canonical_affected_nodes(edges, target_node=target))
                    self.assertEqual(c1.owner_affected_digest(state, owner, target), canonical.affected_digest(expected))
                    compared += 1
        self.assertGreater(compared, 100)
        with self.assertRaises(canonical.D3CanonicalError):
            c1.fast_affected_nodes(edges, target_node=targets[0], allowed_nodes=torch.zeros_like(allowed))

    def test_shared_static_delete_equals_delete_node(self):
        data = self.parent.data
        for target in [r.target_node for r in self.requests]:
            expected, actual = delete_node(data, target), c1.delete_node_shared_static(data, target)
            keys = sorted(expected.keys() if callable(expected.keys) else expected.keys)
            self.assertEqual(keys, sorted(actual.keys() if callable(actual.keys) else actual.keys))
            for key in keys:
                self.assertTrue(same(expected[key], actual[key]), key)
            self.assertIs(actual.x, data.x)
            self.assertIsNot(actual.train_mask, data.train_mask)
            data = actual
        with self.assertRaises(ValueError):
            c1.delete_node_shared_static(data, -1)

    def test_fast_pack_equals_pack_cold_view(self):
        for backend_x in (None, 'override'):
            backend = self.original
            view = self.states[3]
            if backend_x:
                view = replace(view, data=view.data.clone())
                view.data.x = view.data.x.clone()
                view.data.x.view(-1)[0] += 1
            backend._cold_tensor_digests = None
            expected = pack_cold_view(backend, view)
            backend._cold_tensor_digests = c1.FastExactTensorDigests()
            actual = c1.fast_pack_cold_view(backend, view)
            for field in fields(expected):
                self.assertTrue(same(getattr(expected, field.name), getattr(actual, field.name)), field.name)
        backend._cold_tensor_digests = None

    def test_fast_prediction_cache_matches_exact_cache(self):
        exact, fast = ExactOwnerPredictionCache(self.optimized), c1.FastOwnerPredictionCache(self.optimized)
        for state in self.states:
            self.optimized._cold_tensor_digests = None
            expected = exact.output(state)
            self.optimized._cold_tensor_digests = c1.FastExactTensorDigests()
            actual = fast.output(state)
            self.assertEqual(expected.probabilities.tobytes(), actual.probabilities.tobytes())
            self.assertEqual(expected.parameters.tobytes(), actual.parameters.tobytes())
            self.assertEqual(expected.accuracy, actual.accuracy)
        self.assertEqual(exact.model_evaluations, fast.model_evaluations)
        self.assertGreater(fast.model_digests.hits, 0)
        self.optimized.reset_prediction_cache()

    def test_base_headers_and_resolution_equal_base_service(self):
        base = withdrawal.WithdrawalColdPrefix(self.optimized, validator='prefix', auto_publish_query_cache=False)
        fast = c1.base_service_class(withdrawal.WithdrawalColdPrefix)(
            self.optimized, validator='prefix', auto_publish_query_cache=False)
        state = base.initial_state(self.parent, dataset_sha256=self.parent.data._e1_dataset_sha256)
        view = base.logical_state_view(state)
        for other in self.requests:
            owner = self.optimized.owner_shard(view, other.target_node)
            probe = replace(other, step=view.step)
            self.assertEqual(base._delta_header(state, view, probe, owner),
                             fast._delta_header(state, view, probe, owner))
        views, _ = c1.project_views(fast, view, self.requests[:4])
        expected = native.prepare_cold_prefix_views(self.optimized, view, self.requests[:4])
        self.assertEqual(len(views), len(expected))
        for got, want in zip(views, expected):
            self.assertEqual(native.pilot.backend_state_fingerprint(got), native.pilot.backend_state_fingerprint(want))

    def test_base_pipelined_runs_equal_base_runs_and_fresh(self):
        for aborted in (frozenset(), frozenset({1})):
            committed, queries = withdrawal.committed_stream(self.requests, self.queries, aborted)
            gold = native.pilot.execute(self.original, self.parent, committed, queries, 'fresh', None, reference=[])
            reference = [r['observed'] for r in gold['prefixes']]
            for validator in ('prefix', 'owner_scope', 'counter'):
                for window, workers in ((1, 1), (4, 4), (8, 2)):
                    with self.subTest(aborted=sorted(aborted), validator=validator, window=window, workers=workers):
                        runs = {}
                        for coordinator in ('base', 'pipeline'):
                            runs[coordinator] = runner.execute(self.optimized, self.parent, self.requests, self.queries,
                                'method', pipeline_pool(self.original, workers), window=window, validator=validator,
                                aborted=aborted, coordinator=coordinator, reference=reference)
                        self.assertEqual(runs['pipeline']['final_state'], gold['final_state'])
                        self.assertEqual(runs['pipeline']['output_hashes'], runs['base']['output_hashes'])
                        for key in ('constructed', 'realized_reuse', 'invalidated_candidates',
                                    'superseded_candidates', 'cancelled_candidates', 'folds'):
                            self.assertEqual(runs['pipeline'][key], runs['base'][key], key)
        with self.assertRaises(ValueError):
            runner.execute(self.original, self.parent, self.requests, self.queries, 'legacy_parallel',
                           pipeline_pool(self.original, 2), coordinator='pipeline')


if __name__ == '__main__':
    unittest.main()
