import unittest
from types import SimpleNamespace
from unittest.mock import patch

from deltacache.execution import launch_ready_pool


class Connection:
    def __init__(self, index, events):
        self.index, self.events, self.loaded = index, events, False

    def send(self, message):
        self.events.append((self.index, message[0]))
        if message[0] == 'load':
            self.loaded = True

    def poll(self, timeout=0):
        return self.loaded

    def recv(self):
        if not self.loaded:
            raise AssertionError('Read before load')
        self.loaded = False
        return ('loaded', 10)


class LaunchReadyTests(unittest.TestCase):
    def pool(self, eager):
        pool = launch_ready_pool.LaunchReadyPool.__new__(launch_ready_pool.LaunchReadyPool)
        events = []
        pool.workers = [(None, Connection(i, events)) for i in range(2)]
        pool.pending, pool.cache = set(), {}
        pool.transferred_bytes, pool.eager_start = 0, eager
        return pool, events

    def test_eager_launch_releases_verified_worker_before_next_input(self):
        pool, events = self.pool(True)
        requests = [SimpleNamespace(step=i) for i in range(2)]
        with patch.object(launch_ready_pool.native.pilot, '_cpu_transfer_snapshot',
                          side_effect=lambda c, v: (c, v)):
            pool.start_prepared(None, [None, None], requests, 'native')
        self.assertEqual(events, [(0, 'load'), (0, 'go'), (1, 'load'), (1, 'go')])
        self.assertEqual(pool.pending, {0, 1})

    def test_disabled_option_retains_original_barrier_protocol(self):
        pool, events = self.pool(False)
        requests = [SimpleNamespace(step=i) for i in range(2)]
        with patch.object(launch_ready_pool.native.pilot, '_cpu_transfer_snapshot',
                          side_effect=lambda c, v: (c, v)):
            pool.start_prepared(None, [None, None], requests, 'native')
        self.assertEqual(events, [(0, 'load'), (1, 'load'), (0, 'go'), (1, 'go')])

    def test_unconsumed_results_and_misaligned_inputs_are_rejected(self):
        pool, _ = self.pool(True)
        request = SimpleNamespace(step=0)
        with self.assertRaises(RuntimeError):
            pool.start_prepared(None, [], [request], 'native')
        pool.cache[0] = b'unconsumed'
        with self.assertRaises(RuntimeError):
            pool.start_prepared(None, [None], [request], 'native')


if __name__ == '__main__':
    unittest.main()
