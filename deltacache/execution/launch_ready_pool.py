"""Optional per-worker launch without changing the original baseline path."""
from multiprocessing.connection import wait

from deltacache.execution import cold_prefix_pool as native
from deltacache.core.compact_prefix import pack_cold_view


class LaunchReadyPool(native.NativePool):
    eager_start = False

    def start_prepared(self, context, views, requests, mode):
        if not self.eager_start:
            return super().start_prepared(context, views, requests, mode)
        if (self.pending or self.cache or not 1 <= len(requests) <= len(self.workers)
                or len(views) != len(requests)):
            raise RuntimeError('Pool is not drained or batch has invalid size')
        self.active = [c for _, c in self.workers[:len(requests)]]
        self.pending = {r.step for r in requests}
        if len(self.pending) != len(requests):
            raise ValueError('Duplicate pending step')
        loading = []

        def release_ready(ready):
            for connection in ready:
                self.receive(connection, 'loaded')
                connection.send(('go', None))
                loading.remove(connection)

        for connection, view, request in zip(self.active, views, requests):
            if mode == 'native_compact':
                cpu_context, cpu_view = context, pack_cold_view(self.transport_backend, view)
            else:
                cpu_context, cpu_view = native.pilot._cpu_transfer_snapshot(context, view)
            packed = native.pickle.dumps((cpu_context, cpu_view, mode, [request]),
                                          protocol=native.pickle.HIGHEST_PROTOCOL)
            self.transferred_bytes += len(packed)
            connection.send(('load', packed))
            loading.append(connection)
            # A connection leaves loading immediately after go. Result messages
            # remain exclusively owned by the existing ordered get() path.
            release_ready([c for c in loading if c.poll()])
        while loading:
            ready = wait(loading, timeout=300)
            if not ready:
                raise TimeoutError('No worker load acknowledgement in 300 seconds')
            release_ready(ready)
