"""No reserved confirmation units are run by these CPU semantics checks."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from deltacache.execution import distinct_owner_batch as runner
from tests.test_window_variants import InlinePool


class MatchedInlinePool(InlinePool):
    def start_window(self, context, view, mode, jobs):
        if mode != 'parallel' or self.pending or self.cache:
            raise ValueError('Expected drained owner-chain CPU pool')
        self.pending = {r.step for job in jobs for r in job}
        backend = self.transport_backend
        service = runner.pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
        for job in jobs:
            local = backend.clone_state(view)
            for request in job:
                owner, model, _ = backend.retrain_owner(local, request)
                self.cache[request.step] = dict(request_id=request.request_id, target=request.target_node,
                    owner=owner, base_version=local.shard_versions[owner], model=model)
                local = service._logical_successor(local, replace(request, step=local.step), owner, model)


class ConfirmationExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner.common.torch.set_num_threads(2)
        cls.data = runner.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = runner.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='confirmation-test', seed=41169, device='cpu', num_shards=4,
            shard_epochs=2, hidden_channels=8)
        cls.original = runner.common.PlainGraphEraserAdapter(config, cls.data)
        cls.optimized = runner.common.PlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), cls.data)
        cls.parent = cls.original.initial_state()

    def test_four_flows_preserve_baseline_and_both_method_options(self):
        for index, workload in enumerate(runner.WORKLOADS):
            with self.subTest(workload=workload):
                spec = runner.pilot.CellSpec(cell_id='confirm-test-' + str(index), kind='lifecycle',
                    dataset='synthetic_smoke', workload=workload, query_delete_ratio=1,
                    model_seed=41169, stream_seed=731001 + index)
                schedule = runner.pilot.build_schedule(spec, self.parent, deletions=64)
                self.assertEqual(len(set(schedule.targets)), 64)
                self.assertEqual(len(schedule.query_steps), 64)
                requests = tuple(runner.pilot.DeletionRequest(f'test-{index}-{i}', i, target)
                    for i, target in enumerate(schedule.targets[:8]))
                gold = runner.pilot.execute(self.original, self.parent, requests,
                    schedule.query_steps, 'fresh', None, reference=[])
                reference = [p['observed'] for p in gold['prefixes']]
                for arm, method in [('legacy_parallel', 'full'), ('method', 'full'), ('method', 'no_new')]:
                    backend = self.original if arm == 'legacy_parallel' else self.optimized
                    result = runner.execute(backend, self.parent, requests, schedule.query_steps,
                        arm, method, MatchedInlinePool(self.original), reference)
                    self.assertEqual(result['final_state'], gold['final_state'])
                    self.assertEqual(result['output_hashes'], gold['output_hashes'])
                    self.assertEqual(len(result['prefixes']), 8)

    def test_pending_or_wrong_method_locks_are_rejected(self):
        # Method locks name the method only; source files are not hash-bound.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'method_lock.json'
            good = dict(status='LOCKED', method='full', development_evidence=['CPU test fixture only'])
            path.write_text(json.dumps(good))
            self.assertEqual(runner.check_method_lock(path), good)
            for change in ['pending', 'method']:
                bad = json.loads(json.dumps(good))
                if change == 'pending': bad['status'] = 'PENDING'
                else: bad['method'] = 'deltacache_pipeline'
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError): runner.check_method_lock(path)


if __name__ == '__main__':
    unittest.main()
