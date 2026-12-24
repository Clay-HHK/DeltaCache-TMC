"""CPU protocol simulation with real serialization, training and fresh parity."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import launch_ready_pool
from deltacache.execution import visible_window_pool
from deltacache.execution import visible_window_driver as runner


class CPUConnection:
    def __init__(self, backend, builds):
        self.backend, self.builds, self.messages = backend, builds, []

    def poll(self, timeout=0):
        return bool(self.messages)

    def recv(self):
        return self.messages.pop(0)

    def send(self, message):
        operation, payload = message
        if operation == 'load':
            if self.messages:
                raise AssertionError('Overwrote unread worker messages')
            self.context, self.view, self.mode, self.requests = native.pickle.loads(payload)
            if self.requests[0].step < 4:
                self.backend._cold_tensor_digests = None
            if self.mode == 'native_compact':
                self.view = native.unpack_cold_view(self.backend, self.view)
            self.messages.append(('loaded', 1))
        elif operation == 'go':
            service = native.pilot.GraphAwareDeltaCache(self.backend, auto_publish_query_cache=False)
            view = self.view
            for request in self.requests:
                self.builds.append(request.step)
                if self.mode == 'native_compact':
                    result = native.build_cold_prefix_candidate(self.backend, self.context, view, request)
                elif self.mode == 'parallel':
                    owner, model, _ = self.backend.retrain_owner(view, request)
                    result = dict(request_id=request.request_id, target=request.target_node,
                        owner=owner, base_version=view.shard_versions[owner], model=model)
                    view = service._logical_successor(view, replace(request, step=view.step), owner, model)
                else:
                    raise AssertionError(self.mode)
                packed = native.pickle.dumps(result)
                self.messages.append(('result', request.step, packed, dict(step=request.step,
                    compute_ns=1, result_bytes=len(packed), device='cpu', peak_allocated_bytes=0)))
        else:
            raise AssertionError(operation)


def cpu_pool(backend, workers):
    pool = visible_window_pool.VisiblePool.__new__(visible_window_pool.VisiblePool)
    pool.transport_backend = backend
    pool.builds = []
    pool.workers = [(None, CPUConnection(backend, pool.builds)) for _ in range(workers)]
    pool.pending, pool.cache, pool.rows = set(), {}, []
    pool.transferred_bytes = 0
    return pool


def reverse_ready(connections, timeout):
    return [connection for connection in reversed(connections) if connection.poll()]


class VisibleExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.torch.set_num_threads(2)
        data = native.common.load_dataset('synthetic_smoke', '.', split_seed=2024).data
        config = native.common.BackendConfig(dataset='synthetic_smoke', data_root='.',
            stream_id='visible-cpu', seed=41169, device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        cls.original = native.common.PlainGraphEraserAdapter(config, data)
        cls.optimized = native.common.PlainGraphEraserAdapter(replace(config, reuse_owner_predictions=True), data)
        cls.parent = cls.original.initial_state()
        cls.requests = tuple(native.common.requests_for(cls.parent, 'interleaved_same_owner'))
        nodes = tuple(cls.parent.data.test_mask.nonzero(as_tuple=True)[0][:4].tolist())
        cls.queries = tuple((nodes,) for _ in cls.requests)
        cls.gold = native.pilot.execute(cls.original, cls.parent, cls.requests,
            cls.queries, 'fresh', None, reference=[])
        cls.reference = [row['observed'] for row in cls.gold['prefixes']]

    def setUp(self):
        for module in [native.pilot, launch_ready_pool, visible_window_pool]:
            context = patch.object(module, 'wait', reverse_ready)
            context.start()
            self.addCleanup(context.stop)

    def test_all_window_worker_combinations_with_partial_tail_match_fresh(self):
        requests = self.requests[:7]
        gold = native.pilot.execute(self.original, self.parent, requests,
            self.queries, 'fresh', None, reference=[])
        for window in (1, 2, 4, 8):
            for workers in (1, 2, 4):
                for arm in ('legacy_parallel', 'method'):
                    with self.subTest(window=window, workers=workers, arm=arm):
                        pool = cpu_pool(self.original, workers)
                        actual = runner.execute(self.original if arm == 'legacy_parallel' else self.optimized,
                            self.parent, requests, self.queries, arm, pool, window=window, reference=self.reference)
                        self.assertEqual(actual['final_state'], gold['final_state'])
                        self.assertEqual(actual['output_hashes'], gold['output_hashes'])
                        self.assertEqual(sorted(pool.builds), list(range(7)))
                        self.assertFalse(pool.pending or pool.cache)
                        self.assertEqual(actual['folds'], 1 if arm == 'method' else 0)
                        self.assertEqual(actual['final_live_overlays'], 3 if arm == 'method' else 0)

    def test_default_window_matches_frozen_driver_semantics(self):
        for arm, prior in [('legacy_parallel', 'legacy_parallel'), ('method', 'optimized_delta')]:
            backend = self.original if arm == 'legacy_parallel' else self.optimized
            actual = runner.execute(backend, self.parent, self.requests, self.queries, arm,
                cpu_pool(self.original, 4), method='no_new', reference=self.reference)
            expected = native.execute(backend, self.parent, self.requests, self.queries,
                prior, cpu_pool(self.original, 4), self.reference)
            self.assertEqual(actual['final_state'], expected['final_state'])
            self.assertEqual(actual['output_hashes'], expected['output_hashes'])

    def test_exogenous_arrivals_admit_only_current_burst_without_fill_wait(self):
        class Clock:
            now = 0
            def __call__(self): return self.now
            def sleep(self, seconds): self.now += round(seconds * 1e9)
        arrivals = tuple(i // 2 * 1_000_000 for i in range(7))
        for arm in ('legacy_parallel', 'method'):
            clock = Clock()
            result = runner.execute(self.original if arm == 'legacy_parallel' else self.optimized,
                self.parent, self.requests[:7], self.queries, arm, cpu_pool(self.original, 1),
                window=8, arrival_offsets_ns=arrivals, reference=self.reference,
                clock_ns=clock, sleep=clock.sleep)
            self.assertEqual([row['batch_size'] for row in result['timeline']], [2, 2, 2, 2, 2, 2, 1])
            for row in result['timeline']:
                self.assertGreaterEqual(row['admitted_ns'], row['arrival_ns'])
                self.assertGreaterEqual(row['commit_latency_ns'], 0)
                self.assertEqual(row['query_complete_ns'], arrivals[row['step']])

    def test_invalid_arrivals_and_wrong_worker_results_fail_closed(self):
        for values in [(), (1, 0), (-1,), (False,), (0.,)]:
            with self.assertRaises(ValueError): runner.ArrivalGate(values)
        pool = cpu_pool(self.original, 2)
        service = runner.TransactionalColdPrefixDeltaCache(self.optimized)
        state = service.initial_state(self.parent, dataset_sha256=self.parent.data._e1_dataset_sha256)
        views = service.prepare_visible_batch(state, self.requests, window=8)
        pool.start_prepared(native.ColdPrefixContext.from_state(state), views, self.requests, 'native_compact')
        connection = pool.workers[1][1]
        message = connection.messages[0]
        connection.messages[0] = (message[0], 0, *message[2:])
        with self.assertRaisesRegex(RuntimeError, 'wrong-worker'):
            pool.get(0)


if __name__ == '__main__':
    unittest.main()
