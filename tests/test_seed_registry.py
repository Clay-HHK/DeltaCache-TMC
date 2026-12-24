import json
import tempfile
import unittest
from pathlib import Path

from deltacache.workloads.seed_registry import declared_registry, load_registry


class ConfirmationRegistryTests(unittest.TestCase):
    def test_fixed_matrix_has_five_distinct_models_and_forty_distinct_streams(self):
        registry = declared_registry()
        self.assertEqual(registry, declared_registry())
        seeds = [u['model_seed'] for u in registry['units']]
        streams = [s for unit in registry['units'] for values in unit['streams'].values() for s in values.values()]
        self.assertEqual(len(set(seeds)), 5)
        self.assertEqual(len(set(streams)), 40)
        self.assertFalse(set(seeds) & {41169, 43149, 56930})
        self.assertEqual(len(registry['datasets']) * len(registry['workloads']) * len(seeds)
            * registry['timing_repeats'] * registry['arms'], 240)

    def test_changed_seed_and_incomplete_matrix_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'registry.json'
            for field in ['seed', 'matrix']:
                registry = declared_registry()
                path.write_text(json.dumps(registry))
                self.assertEqual(load_registry(path), registry)
                if field == 'seed':
                    registry['units'][0]['model_seed'] += 1
                else:
                    registry['workloads'].pop()
                path.write_text(json.dumps(registry))
                with self.assertRaises(ValueError):
                    load_registry(path)


if __name__ == '__main__':
    unittest.main()
