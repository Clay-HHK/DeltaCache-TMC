"""Contract tests for the explicitly separate mutable aggregation backend."""
import copy
import unittest
from dataclasses import replace

from deltacache.execution import runner_common as common
from deltacache.backends.group_aggregation import AggregationBackend, fingerprint, scenarios


class AggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.torch.set_num_threads(2)
        loaded = common.load_dataset('synthetic_smoke', '.', split_seed=2024)
        config = common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='aggregation-unit', seed=41169, device='cpu', num_shards=4,
            shard_epochs=3, hidden_channels=8)
        cls.plain = common.PlainGraphEraserAdapter(config, loaded.data)
        cls.parent = cls.plain.initial_state()
        cls.backend = AggregationBackend(cls.plain, group_size=4)
        cls.state = cls.backend.initial_state(cls.parent)
        cls.traces = scenarios(cls.state, cls.backend, deletions=8)

    def test_fresh_graph_matches_independent_plain_transition(self):
        request = self.traces['cross_owner'][0]
        actual, _ = self.backend.fresh(self.state, request)
        expected = self.plain.fresh_unlearn(self.parent, request).next_state
        self.assertEqual(common.backend_state_fingerprint(actual.base),
                         common.backend_state_fingerprint(expected))

    def test_current_candidate_matches_fresh_exactly(self):
        request = self.traces['cross_owner'][1]
        request = replace(request, step=0)
        candidate = self.backend.build(self.state, request)
        self.assertTrue(self.backend.validate(self.state, request, candidate, 'full_signature'))
        actual, output = self.backend.apply(self.state, request, candidate)
        fresh, expected = self.backend.fresh(self.state, request)
        self.assertEqual(fingerprint(actual), fingerprint(fresh))
        self.assertEqual(output.probabilities.tobytes(), expected.probabilities.tobytes())

    def test_unrelated_owner_is_reusable_without_global_version_match(self):
        first, target = self.traces['unrelated'][:2]
        candidate = self.backend.build(self.state, target)
        current, _ = self.backend.fresh(self.state, first)
        for policy in ('full_signature', 'version_vector', 'owner_counter'):
            self.assertTrue(self.backend.validate(current, target, candidate, policy))
        self.assertFalse(self.backend.validate(current, target, candidate, 'global_version'))
        actual, _ = self.backend.apply(current, target, candidate)
        fresh, _ = self.backend.fresh(current, target)
        self.assertEqual(fingerprint(actual), fingerprint(fresh))

    def test_real_other_owner_change_invalidates_aggregation_reads(self):
        first, target = self.traces['cross_owner'][:2]
        candidate = self.backend.build(self.state, target)
        current, _ = self.backend.fresh(self.state, first)
        self.assertTrue(self.backend.validate(current, target, candidate, 'owner_counter'))
        for policy in ('full_signature', 'version_vector', 'global_version'):
            self.assertFalse(self.backend.validate(current, target, candidate, policy))
        actual, output, accepted = self.backend.route(current, target, candidate, 'full_signature')
        fresh, expected = self.backend.fresh(current, target)
        self.assertFalse(accepted)
        self.assertEqual(fingerprint(actual), fingerprint(fresh))
        self.assertEqual(output.probabilities.tobytes(), expected.probabilities.tobytes())

    def test_same_owner_counter_rejects(self):
        first, target = self.traces['same_owner'][:2]
        candidate = self.backend.build(self.state, target)
        current, _ = self.backend.fresh(self.state, first)
        for policy in ('full_signature', 'version_vector', 'owner_counter', 'global_version'):
            self.assertFalse(self.backend.validate(current, target, candidate, policy))

    def test_payload_and_request_integrity(self):
        request = self.traces['cross_owner'][0]
        candidate = self.backend.build(self.state, request)
        for bad in (replace(candidate, model_payload=candidate.model_payload+b'bad'),
                    replace(candidate, target=request.target_node+1)):
            with self.assertRaises(ValueError):
                self.backend.validate(self.state, request, bad, 'owner_counter')
        with self.assertRaises(ValueError):
            self.backend.validate(self.state, replace(request, step=1), candidate, 'owner_counter')

    def test_weights_and_features_are_in_state_audit(self):
        original = fingerprint(self.state)
        changed = copy.deepcopy(self.state)
        changed.weights[0] += 0.01
        self.assertNotEqual(original, fingerprint(changed))
        changed = copy.deepcopy(self.state)
        changed.base.data.x[0, 0] += 1
        self.assertNotEqual(original, fingerprint(changed))

    def test_omitted_cross_model_dependency_is_detectable(self):
        first, target = self.traces['cross_owner'][:2]
        owner = self.plain.owner_shard(self.parent, first.target_node)
        field = f'aggregation.model.{owner}'
        candidate = self.backend.build(self.state, target)
        current, _ = self.backend.fresh(self.state, first)
        self.assertFalse(self.backend.validate(current, target, candidate, 'full_signature'))
        self.assertTrue(self.backend.validate(current, target, candidate, 'full_signature',
                                             omit=(field,)))

    def test_nonaggregation_commit_does_not_restore_old_weights(self):
        # The target reads no aggregation input and must preserve any weights
        # that changed since candidate construction.
        request = self.traces['unrelated'][0]
        candidate = self.backend.build(self.state, request)
        changed = copy.deepcopy(self.state)
        changed = replace(changed, weights=common.torch.softmax(common.torch.arange(4).float(), dim=0))
        actual, _ = self.backend.apply(changed, request, candidate)
        self.assertEqual(actual.weights.numpy().tobytes(), changed.weights.numpy().tobytes())

    def test_trace_selection_is_deterministic_unique_and_legal(self):
        again = scenarios(self.state, self.backend, deletions=8)
        self.assertEqual(again, self.traces)
        for requests in again.values():
            self.assertEqual(len({r.target_node for r in requests}), 8)
            self.assertEqual([r.step for r in requests], list(range(8)))
            self.assertTrue(all(bool(self.parent.data.train_mask[r.target_node]) for r in requests))

    def test_grouped_backend_has_distinct_identity(self):
        other = AggregationBackend(self.plain, group_size=1)
        state = other.initial_state(self.parent)
        self.assertNotEqual(state.parent_id, self.state.parent_id)
        self.assertTrue(common.torch.equal(state.weights, common.torch.ones(4)))


if __name__ == '__main__':
    unittest.main()
