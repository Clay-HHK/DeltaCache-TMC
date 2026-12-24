"""CPU integration checks for independent version decisions and real routing."""
import unittest
from unittest.mock import patch

from deltacache.execution import runner_common as pilot
from deltacache.execution.owner_version_cache import OwnerVersionCache
from deltacache.core import GraphAwareDeltaCache, CommitRoute
from deltacache.core.oracle import backend_state_fingerprint
from deltacache.state.contracts import DeletionRequest


class PolicyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pilot.torch.set_num_threads(2)
        loaded = pilot.load_dataset("synthetic_smoke", ".", split_seed=2024)
        cfg = pilot.BackendConfig(dataset="synthetic_smoke", data_root=".", stream_id="unit-policy",
                                     seed=41169, device="cpu", num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.backend = pilot.PlainGraphEraserAdapter(cfg, loaded.data)
        cls.parent = cls.backend.initial_state()
        cls.digest = loaded.manifest["dataset_tensor_sha256"]
        cls.requests = pilot.requests_for(cls.parent, "interleaved_same_owner")

    def setUp(self):
        self.full = GraphAwareDeltaCache(self.backend, auto_publish_query_cache=False)
        self.counter = OwnerVersionCache(self.backend, auto_publish_query_cache=False)
        self.state = self.full.initial_state(self.parent, dataset_sha256=self.digest)

    def test_counter_commit_never_calls_full_resolver(self):
        request = self.requests[0]
        candidate = self.full.build_candidate(self.state, request)
        reference = self.backend.fresh_unlearn(self.backend.clone_state(self.parent), request)
        with patch.object(GraphAwareDeltaCache, "_resolve_candidate_context", side_effect=AssertionError("hidden full validation")):
            check, transition = self.counter.route_candidate(self.state, request, candidate)
            self.assertEqual(check.verdict.value, "VALID")
            self.assertEqual(backend_state_fingerprint(self.counter.logical_state_view(transition.next_state)),
                             backend_state_fingerprint(reference.next_state))

    def test_other_owner_change_preserves_real_candidate(self):
        request = self.requests[1]
        candidate = self.full.build_candidate(self.state, request)
        changed = self.full.apply_fresh(self.state, self.requests[0], route=CommitRoute.FRESH_DIRECT).next_state
        self.assertEqual(self.full.resolve_candidate(changed, request, candidate).verdict.value, "VALID")
        check, transition = self.counter.route_candidate(changed, request, candidate)
        reference = self.backend.fresh_unlearn(self.full.logical_state_view(changed), request)
        self.assertEqual(check.verdict.value, "VALID")
        self.assertEqual(backend_state_fingerprint(self.counter.logical_state_view(transition.next_state)),
                         backend_state_fingerprint(reference.next_state))

    def test_same_owner_change_rejects_and_falls_back(self):
        request = DeletionRequest("same-owner-second", 1, self.requests[2].target_node)
        candidate = self.full.build_candidate(self.state, request)
        changed = self.full.apply_fresh(self.state, self.requests[0], route=CommitRoute.FRESH_DIRECT).next_state
        self.assertEqual(self.full.resolve_candidate(changed, request, candidate).verdict.value, "INVALID")
        check, transition = self.counter.route_candidate(changed, request, candidate)
        reference = self.backend.fresh_unlearn(self.full.logical_state_view(changed), request)
        self.assertEqual(check.verdict.value, "INVALID")
        self.assertEqual(transition.route.value, "FRESH_INVALID")
        self.assertEqual(backend_state_fingerprint(self.counter.logical_state_view(transition.next_state)),
                         backend_state_fingerprint(reference.next_state))

    def test_static_request_binding_is_retained(self):
        candidate = self.full.build_candidate(self.state, self.requests[0])
        wrong = DeletionRequest("wrong-target", 0, self.requests[1].target_node)
        check = self.counter.resolve_candidate(self.state, wrong, candidate)
        self.assertEqual(check.verdict.value, "INVALID")


if __name__ == "__main__":
    unittest.main()
