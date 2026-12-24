"""Bounded worker scheduling for visible windows larger than the GPU count.

At the original W4/P4 setting both entry points delegate to the existing pools.
Only excess jobs are queued. An owner chain remains one serial job; cold-prefix
candidates remain one request per job. No request outside the admitted window
is submitted and no additional worker/GPU is created.
"""
from __future__ import annotations

from collections import deque
from multiprocessing.connection import wait

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution.launch_ready_pool import LaunchReadyPool


class VisiblePool(LaunchReadyPool):
    _queued_mode = False

    def start_prepared(self, context, views, requests, mode):
        if self.pending or self.cache:
            raise RuntimeError('Previous visible window has not drained')
        if len(views) != len(requests):
            raise ValueError('Prepared views and requests differ')
        if len(requests) <= len(self.workers):
            self._queued_mode = False
            return super().start_prepared(context, views, requests, mode)
        self._start_queued([(context, view, mode, [request])
                            for view, request in zip(views, requests)])

    def start_window(self, state, view, mode, jobs):
        if self.pending or self.cache:
            raise RuntimeError('Previous visible window has not drained')
        if len(jobs) <= len(self.workers):
            self._queued_mode = False
            return super().start_window(state, view, mode, jobs)
        self._start_queued([(state, view, mode, job) for job in jobs])

    def _pack(self, job) -> bytes:
        context, view, mode, requests = job
        if mode == 'native_compact':
            context, view = context, native.pack_cold_view(self.transport_backend, view)
        else:
            context, view = native.pilot._cpu_transfer_snapshot(context, view)
        return native.pickle.dumps((context, view, mode, requests), protocol=native.pickle.HIGHEST_PROTOCOL)

    def _start_queued(self, jobs) -> None:
        steps = [r.step for _, _, _, requests in jobs for r in requests]
        if (self.pending or self.cache or not self.workers or not steps
                or len(steps) != len(set(steps)) or any(not job[3] for job in jobs)):
            raise ValueError('Queue needs a drained pool and unique nonempty jobs')
        self._queued_mode = True
        self._waiting_jobs = deque(jobs)
        self._inflight = {}
        self.pending = set(steps)
        self.active = []
        self._launch_wave([connection for _, connection in self.workers])

    def _launch_wave(self, connections) -> None:
        loading = []

        def release(ready):
            for connection in ready:
                self.receive(connection, 'loaded')
                connection.send(('go', None))
                loading.remove(connection)

        for connection in connections:
            if not self._waiting_jobs:
                break
            if connection in self._inflight:
                raise RuntimeError('Attempt to overwrite a running job')
            job = self._waiting_jobs.popleft()
            self._inflight[connection] = {request.step for request in job[3]}
            payload = self._pack(job)
            self.transferred_bytes += len(payload)
            connection.send(('load', payload))
            self.active.append(connection)
            loading.append(connection)
            if self.eager_start:
                release([c for c in loading if c.poll()])
        if self.eager_start:
            while loading:
                ready = wait(loading, timeout=300)
                if not ready:
                    raise TimeoutError('Worker load acknowledgement timed out')
                release(ready)
        else:
            for connection in loading:
                self.receive(connection, 'loaded')
            for connection in loading:
                connection.send(('go', None))

    def get(self, step):
        if not self._queued_mode:
            return super().get(step)
        if step not in self.pending:
            raise RuntimeError('Request was not scheduled or was consumed twice')
        while step not in self.cache:
            ready = wait(self.active, timeout=300)
            if not ready:
                raise TimeoutError('No queued worker result in 300 seconds')
            for connection in ready:
                _, found_step, payload, row = self.receive(connection, 'result')
                expected = self._inflight[connection]
                if found_step not in expected or found_step not in self.pending or found_step in self.cache:
                    raise RuntimeError('Duplicate, foreign or wrong-worker result')
                expected.remove(found_step)
                self.cache[found_step] = payload
                self.rows.append(row)
                if not expected:
                    del self._inflight[connection]
                    self.active.remove(connection)
                    self._launch_wave([connection])
        self.pending.remove(step)
        result = native.pickle.loads(self.cache.pop(step))
        if not self.pending and (self.cache or self._waiting_jobs or self._inflight):
            raise RuntimeError('Visible window ended before the pool drained')
        return result
