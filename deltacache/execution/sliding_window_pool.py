"""Continuous per-worker dispatch for the pipelined outer driver.

The worker processes and their load/go/result protocol are the unchanged
native workers. Differences from the window pools: a job is sent to a worker
as soon as that worker is free, `go` follows `load` without a coordinator
round trip, and results are returned as events tagged with the dispatching
job, so a request may be rebuilt after a withdrawal without step ambiguity.
One job runs per worker; a running job cannot be preempted.
"""
from __future__ import annotations

from multiprocessing.connection import wait
from time import monotonic

from deltacache.execution import cold_prefix_pool as native


class PipelinePool(native.NativePool):
    def reset_run(self) -> None:
        if getattr(self, 'busy', None):
            raise RuntimeError('Pipeline pool still has running jobs')
        self.busy = {}

    @property
    def idle(self) -> list:
        busy = getattr(self, 'busy', {})
        return [connection for _, connection in self.workers if connection not in busy]

    def submit(self, connection, payload: tuple, items: list) -> None:
        """Send one job; `items` are the caller's tokens, one per request in order."""
        if connection in self.busy or not items or len(items) != len(payload[3]):
            raise RuntimeError('Worker busy or job/token mismatch')
        packed = native.pickle.dumps(payload, protocol=native.pickle.HIGHEST_PROTOCOL)
        self.transferred_bytes += len(packed)
        connection.send(('load', packed))
        connection.send(('go', None))
        self.busy[connection] = dict(items=list(items), steps=[r.step for r in payload[3]], received=0)

    def poll(self, timeout) -> list:
        """Wait up to `timeout` seconds (None: until an event); return result events."""
        if not self.busy:
            return []
        events = []
        for connection in wait(list(self.busy), timeout=timeout):
            while connection in self.busy and connection.poll():
                message = self.receive(connection)
                if message[0] == 'loaded':
                    continue
                if message[0] != 'result':
                    raise RuntimeError(f'Unexpected worker message {message[0]}')
                _, step, payload, row = message
                job = self.busy[connection]
                if step != job['steps'][job['received']]:
                    raise RuntimeError('Out-of-order or wrong-worker result')
                events.append((job['items'][job['received']], payload, row))
                self.rows.append(row)
                job['received'] += 1
                if job['received'] == len(job['items']):
                    del self.busy[connection]
        return events

    def drain(self) -> list:
        # A 'loaded' acknowledgement wakes poll() without a result, so the
        # timeout counts real seconds since the last result, not empty polls.
        events = []
        deadline = monotonic() + 300
        while self.busy:
            found = self.poll(max(0.0, deadline - monotonic()))
            if found:
                events.extend(found)
                deadline = monotonic() + 300
            elif monotonic() >= deadline:
                raise TimeoutError('No pipelined worker result in 300 seconds')
        return events
