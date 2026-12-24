"""Content memoization and minimal cold-training transport stay byte-exact."""
import pickle
import sys
import unittest
from dataclasses import replace
from pathlib import Path

from deltacache.execution import runner_common as common
from deltacache.core import ColdPrefixDeltaCache, D3ProtocolError
from deltacache.core.cold_prefix import tensor_digest
from deltacache.core.content_cache import ExactTensorDigests
from deltacache.core.compact_prefix import pack_cold_view, unpack_cold_view


class ExactContentTests(unittest.TestCase):
    def test_digest_is_identical_after_hits_layout_changes_and_eviction(self):
        cache = ExactTensorDigests(max_entries=2)
        for tensor in (common.torch.zeros(3), common.torch.tensor(4.),
                       common.torch.zeros(0, 2), common.torch.arange(12).reshape(3, 4).T):
            self.assertEqual(cache.digest('x', tensor), tensor_digest(tensor))
            self.assertEqual(cache.digest('x', tensor.clone()), tensor_digest(tensor))
        for i in range(6):
            tensor = common.torch.tensor([i], dtype=common.torch.int64)
            self.assertEqual(cache.digest(i, tensor), tensor_digest(tensor))
        self.assertEqual(len(cache.entries), 2)
        self.assertGreater(cache.hits, 0)

    def test_numpy_and_data_writes_cannot_hide_behind_version_counter(self):
        cache = ExactTensorDigests()
        value = common.torch.ones(4)
        first = cache.digest('x', value)
        version = value._version
        value.numpy()[0] = 3
        self.assertEqual(value._version, version)
        self.assertNotEqual(cache.digest('x', value), first)
        self.assertEqual(cache.digest('x', value), tensor_digest(value))
        before = cache.digest('x', value)
        value.data[1] = 7
        self.assertNotEqual(cache.digest('x', value), before)

    def test_signed_zero_and_same_bytes_new_shapes_have_distinct_digests(self):
        cache = ExactTensorDigests()
        value = common.torch.zeros(4)
        first = cache.digest('x', value)
        value.numpy()[0] = -0.0
        second = cache.digest('x', value)
        self.assertNotEqual(first, second)
        self.assertNotEqual(second, cache.digest('x', value.reshape(2, 2)))


class CompactTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.torch.set_num_threads(2)
        loaded = common.load_dataset('synthetic_smoke', '.', split_seed=2024)
        config = common.BackendConfig(dataset='synthetic_smoke', data_root='.', stream_id='compact-test',
            seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.backend = common.PlainGraphEraserAdapter(config, loaded.data)
        cls.parent = cls.backend.initial_state()
        cls.requests = common.requests_for(cls.parent, 'interleaved_same_owner')[:4]

    def setUp(self):
        self.service = ColdPrefixDeltaCache(self.backend)
        self.state = self.service.initial_state(self.parent, dataset_sha256='a' * 64)

    def test_compact_transport_builds_identical_candidates_for_all_prefixes(self):
        views = self.service.prepare_prefix_batch(self.state, self.requests)
        for view, request in zip(views, self.requests):
            packet = pack_cold_view(self.backend, view)
            self.assertEqual(packet.static_overrides, {})
            self.assertNotIn('shard_models', packet.state_fields)
            self.assertNotIn('x', packet.data_fields)
            restored = unpack_cold_view(self.backend, pickle.loads(pickle.dumps(packet)))
            actual = self.service.build_prefix_candidate(self.state, restored, request)
            expected = self.service.build_prefix_candidate(self.state, view, request)
            self.assertEqual(actual, expected)

    def test_changed_static_input_is_carried_and_resident_mismatch_rejected(self):
        view = self.backend.clone_state(self.parent)
        view.data.x.numpy()[0, 0] += 1
        packet = pack_cold_view(self.backend, view)
        self.assertIn('x', packet.static_overrides)
        restored = unpack_cold_view(self.backend, packet)
        self.assertEqual(tensor_digest(view.data.x), tensor_digest(restored.data.x))
        with self.assertRaises(D3ProtocolError):
            unpack_cold_view(self.backend, replace(packet, static_overrides={}))
        with self.assertRaises(D3ProtocolError):
            unpack_cold_view(self.backend, replace(packet, model_count=1))

    def test_prediction_cache_detects_numpy_feature_write_after_gpu_style_reuse(self):
        fast = common.PlainGraphEraserAdapter(replace(self.backend.config, reuse_owner_predictions=True), self.backend._data)
        state = self.backend.clone_state(self.parent)
        for delta in (0, 1, -1):
            state.data.x.numpy()[0, 0] += delta
            actual, expected = fast.ensemble_output(state), self.backend.ensemble_output(state)
            self.assertEqual(actual.probabilities.tobytes(), expected.probabilities.tobytes())


if __name__ == '__main__':
    unittest.main()
