"""High-owner, exact-count, fold/tail and default-identity sensitivity checks."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from deltacache.execution import visible_window_driver as runner
from deltacache.backends.variants import ParameterizedPlainGraphEraserAdapter
from tests.test_visible_window_driver import cpu_pool, reverse_ready
from deltacache.core.capabilities import (
    D3_PLAIN_BACKEND, descriptor_for_identity, plain_descriptor_for_shard_count,
)
from deltacache.core.cold_prefix import require_cold_plain


class ParameterBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        cls.data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        cls.config = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='parameter-test', seed=41169, device='cpu', num_shards=20,
            shard_epochs=2, hidden_channels=8)

    def setUp(self):
        for module in (native.pilot, launch_ready_pool, visible_window_pool):
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def test_exact_shards_high_owner_and_tail_match_fresh(self):
        for count in (10, 20, 40):
            with self.subTest(shards=count):
                config = replace(self.config, num_shards=count)
                original = ParameterizedPlainGraphEraserAdapter(config, self.data)
                optimized = ParameterizedPlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), self.data)
                parent = original.initial_state()
                self.assertEqual(len(parent.shard_models), count)
                self.assertEqual(len(parent.shard_versions), count)
                self.assertEqual(set(parent.shard_assignment[parent.data.train_mask].tolist()), set(range(count)))
                owners = (count-1, 0, count-1, 1, count-2, 0, count-2)
                used, requests = {}, []
                for step, owner in enumerate(owners):
                    nodes = ((parent.shard_assignment == owner) & parent.data.train_mask).nonzero(as_tuple=True)[0].tolist()
                    offset = used.get(owner, 0)
                    used[owner] = offset + 1
                    requests.append(native.pilot.DeletionRequest(f's{count}:{step}', step, nodes[offset]))
                queries = tuple(((0, 1),) for _ in requests)
                gold = native.pilot.execute(original, parent, requests, queries, 'fresh', None, reference=[])
                reference = [row['observed'] for row in gold['prefixes']]
                for arm in ('legacy_parallel', 'method'):
                    result = runner.execute(original if arm == 'legacy_parallel' else optimized,
                        parent, requests, queries, arm, cpu_pool(original, 2), window=8, reference=reference)
                    self.assertEqual(result['final_state'], gold['final_state'])
                    self.assertEqual(result['output_hashes'], gold['output_hashes'])
                    if arm == 'method':
                        self.assertEqual((result['folds'], result['final_live_overlays']), (1, 3))

    def test_default_twenty_matches_historical_parent_and_training_code(self):
        historical = native.common.PlainGraphEraserAdapter(self.config, self.data)
        new = ParameterizedPlainGraphEraserAdapter(self.config, self.data)
        self.assertEqual(new._configured_backend_descriptor(self.config), D3_PLAIN_BACKEND)
        self.assertEqual(native.pilot.backend_state_fingerprint(historical.initial_state()),
                         native.pilot.backend_state_fingerprint(new.initial_state()))
        for name in ('_retrain_target', 'retrain_owner', '_partition', 'initial_state', 'ensemble_output'):
            self.assertIs(getattr(historical, name).__func__, getattr(new, name).__func__)

    def test_unknown_or_mismatched_identity_is_rejected(self):
        for count in (0, 1, 21, 80, True, 10.):
            with self.assertRaises(ValueError):
                plain_descriptor_for_shard_count(count)
        with self.assertRaises(ValueError):
            descriptor_for_identity('deltacache-d3-plain-grapheraser-shard-sensitivity', 'unknown')
        original = ParameterizedPlainGraphEraserAdapter(replace(self.config, num_shards=40), self.data)
        original.config = replace(original.config, num_shards=20)
        with self.assertRaises(TypeError):
            require_cold_plain(original)


if __name__ == '__main__':
    unittest.main()
