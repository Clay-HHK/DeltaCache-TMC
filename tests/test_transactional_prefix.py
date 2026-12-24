"""Transaction-local reuse and variable visible windows preserve D3 semantics."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from deltacache.execution import runner_common as common
from deltacache.core import ColdPrefixDeltaCache, D3ProtocolError
from deltacache.core.adapter import D3DeltaCacheState
from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache


class TransactionalPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.torch.set_num_threads(2)
        data = common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='r2-test', seed=41169, device='cpu', num_shards=4,
            shard_epochs=2, hidden_channels=8)
        cls.backend = common.PlainGraphEraserAdapter(config, data)
        cls.parent = cls.backend.initial_state()
        cls.requests = common.requests_for(cls.parent, 'interleaved_same_owner')

    def setUp(self):
        self.service = TransactionalColdPrefixDeltaCache(self.backend)
        self.state = self.service.initial_state(self.parent, dataset_sha256='a' * 64)

    def test_variable_windows_and_midwindow_folds_match_fresh(self):
        for window in (1, 2, 3, 4, 8):
            with self.subTest(window=window):
                current = self.state
                fresh = self.backend.clone_state(self.parent)
                for offset in range(0, len(self.requests), window):
                    batch = self.requests[offset:offset + window]
                    views = self.service.prepare_visible_batch(current, batch, window=window)
                    candidates = [self.service.build_prefix_candidate(current, v, r)
                                  for v, r in zip(views, batch)]
                    for request, candidate in zip(batch, candidates):
                        actual = self.service.apply_prefix_candidate(current, request, candidate)
                        expected = self.backend.fresh_unlearn(fresh, request)
                        fresh = expected.next_state
                        current = actual.next_state
                        self.assertEqual(actual.output.probabilities.tobytes(),
                                         expected.output.probabilities.tobytes())
                        self.assertEqual(common.backend_state_fingerprint(
                            self.service.logical_state_view(current)),
                            common.backend_state_fingerprint(fresh))
                        if len(current.overlays) == 4:
                            current = self.service.fold(current)
                self.assertEqual(current.checkpoint_generation, 2)
                self.assertEqual(current.export_folded_state(),
                    self.service.restart_from_folded_state(current).export_folded_state())

    def test_only_one_logical_materialization_in_synchronous_commit(self):
        views = self.service.prepare_visible_batch(self.state, self.requests[:2], window=2)
        candidates = [self.service.build_prefix_candidate(self.state, v, r)
                      for v, r in zip(views, self.requests)]
        current = self.service.apply_prefix_candidate(
            self.state, self.requests[0], candidates[0]).next_state
        original = D3DeltaCacheState._logical_backend_view
        calls = []
        def tracked(state, **kwargs):
            calls.append(id(state))
            return original(state, **kwargs)
        with patch.object(D3DeltaCacheState, '_logical_backend_view', tracked):
            self.service.apply_prefix_candidate(current, self.requests[1], candidates[1])
        self.assertEqual(calls.count(id(current)), 1)

    def test_failed_transaction_clears_context_and_modified_input_falls_back(self):
        request = self.requests[0]
        view, = self.service.prepare_visible_batch(self.state, [request], window=1)
        candidate = self.service.build_prefix_candidate(self.state, view, request)
        with self.assertRaises(D3ProtocolError):
            self.service.apply_prefix_candidate(self.state, request,
                replace(candidate, model_payload=candidate.model_payload + b'bad'))
        self.assertIsNone(self.service._transaction_state)
        altered = self.backend.clone_state(self.parent)
        altered.data.x.numpy()[0, 0] += 1
        state = self.service.initial_state(altered, dataset_sha256='a' * 64)
        check, transition = self.service.route_prefix_candidate(state, request, candidate)
        expected = self.backend.fresh_unlearn(altered, request)
        self.assertEqual(check.verdict.value, 'INVALID')
        self.assertEqual(transition.output.probabilities.tobytes(),
                         expected.output.probabilities.tobytes())
        self.assertIsNone(self.service._transaction_state)

    def test_visibility_order_duplicates_and_empty_batch_are_rejected(self):
        for requests, window in (([], 4), (self.requests[:2], 1),
                (self.requests[:2][::-1], 4), ([self.requests[0]] * 2, 4)):
            with self.assertRaises(D3ProtocolError):
                self.service.prepare_visible_batch(self.state, requests, window=window)

    def test_legacy_fixed_window_entry_keeps_its_contract(self):
        with self.assertRaises(D3ProtocolError):
            ColdPrefixDeltaCache(self.backend).prepare_prefix_batch(
                self.state, self.requests[:2])


if __name__ == '__main__':
    unittest.main()
