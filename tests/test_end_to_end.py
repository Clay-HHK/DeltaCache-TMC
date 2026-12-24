"""CPU checks for the E1 deltacache_pipeline confirmation entry: five arms, fresh parity, lock checks."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_pool
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from experiments import end_to_end as runner
from deltacache.workloads.seed_registry import WORKLOADS
from tests.test_visible_window_driver import CPUConnection, reverse_ready

CONFIGS = [dict(validator='owner_scope', coordinator='base', window=4, same_owner='parallel', repair=True, method='no_new'),
           dict(validator='prefix', coordinator='pipeline', window=4, same_owner='parallel', repair=True, method='no_new')]


def cpu_confirmation_pool(backend, workers):
    pool = runner.ConfirmationPool.__new__(runner.ConfirmationPool)
    pool.transport_backend = backend
    pool.builds = []
    pool.workers = [(None, CPUConnection(backend, pool.builds)) for _ in range(workers)]
    pool.pending, pool.cache, pool.rows, pool.busy = set(), {}, [], {}
    pool.transferred_bytes = 0
    return pool


class V5ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        settings = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.', stream_id='deltacache_pipeline-cpu',
            seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(settings, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(settings, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()

    def setUp(self):
        for module in [native.pilot, launch_ready_pool, visible_window_pool, sliding_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def schedule(self, index, workload, deletions=8):
        spec = native.pilot.CellSpec(cell_id=f'confirmation|synthetic|cpu|{workload}', kind='lifecycle',
            dataset='synthetic_smoke', workload=workload, query_delete_ratio=1, model_seed=41169,
            stream_seed=731001 + index)
        schedule = native.pilot.build_schedule(spec, self.parent, deletions=64)
        requests = tuple(native.pilot.DeletionRequest(f'{spec.cell_id}:{i}', i, t)
                         for i, t in enumerate(schedule.targets[:deletions]))
        return requests, schedule.query_steps

    def test_five_arms_match_fresh_on_every_registered_workload(self):
        for config in CONFIGS:
            for index, workload in enumerate(WORKLOADS):
                with self.subTest(workload=workload, **config), tempfile.TemporaryDirectory() as tmp:
                    requests, query_steps = self.schedule(index, workload)
                    rows = runner.run_stream(Path(tmp), arms=runner.ARMS, config=config, original=self.original,
                        optimized=self.optimized, parent=self.parent, requests=requests, query_steps=query_steps,
                        pool=cpu_confirmation_pool(self.original, 4), repeats=1, order_seed=index,
                        row_fields=dict(dataset='synthetic_smoke', workload=workload))
                    self.assertEqual(sorted(r['arm'] for r in rows), sorted(runner.ARMS))
                    self.assertTrue(all(r['mismatches'] == 0 for r in rows))
                    audits = sorted(p.name for p in Path(tmp).glob('*_audit.json'))
                    self.assertEqual(len(audits), len(runner.ARMS))

    def lock(self, **changes):
        value = dict(status='LOCKED', method='deltacache_pipeline', config=dict(CONFIGS[0]), development_evidence=['pilot'])
        value.update(changes)
        return value

    def check(self, value):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lock.json'
            path.write_text(json.dumps(value))
            return runner.load_method_config(path)

    def test_lock_checker_accepts_config_lock_and_rejects_bad_records(self):
        # Locks carry the configuration only; source files are not hash-bound.
        self.assertEqual(self.check(self.lock())['method'], 'deltacache_pipeline')
        for bad in (self.lock(status='SELECTED'), self.lock(method='no_new'),
                    self.lock(config=dict(CONFIGS[0], validator='counter')),
                    self.lock(config=dict(CONFIGS[0], window=8))):
            with self.assertRaises(ValueError):
                self.check(bad)

    def test_config_accepts_only_registered_values(self):
        for config in CONFIGS:
            self.assertEqual(runner.check_config(dict(config)), config)
        for change in (dict(same_owner='chain'), dict(repair=False), dict(method='full'), dict(coordinator='fast')):
            with self.assertRaises(ValueError):
                runner.check_config(dict(CONFIGS[0], **change))
        with self.assertRaises(ValueError):
            runner.check_config(dict(CONFIGS[0], extra=1))


if __name__ == '__main__':
    unittest.main()
