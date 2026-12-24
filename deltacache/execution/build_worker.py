"""Worker process that builds transition deltas for DeltaCache.

Mode 'deltacache_compact' unpacks a compact view against the resident features
and labels, verified by digest, and trains with the GCN normalization cached
across epochs. The training graph is fixed within one retraining, so the cached
normalization gives bit-identical models. The remaining modes call the same
functions as cold_prefix_pool.worker_main and serve the baselines.
"""
from __future__ import annotations

import copy
import os
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as functional

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import deltacache_coordinator
from deltacache.state.backends.common import new_model, set_deterministic_seed
from deltacache.execution.sliding_window_pool import PipelinePool
from deltacache.execution.profiled_pool import rss_bytes
from deltacache.execution.launch_ready_pool import LaunchReadyPool
from deltacache.execution.visible_window_pool import VisiblePool

DELTACACHE_MODE = 'deltacache_compact'
DELTACACHE_NO_NORM_CACHE_MODE = 'deltacache_compact_no_norm_cache'  # ablation: original training code
DELTACACHE_MODES = (DELTACACHE_MODE, DELTACACHE_NO_NORM_CACHE_MODE)


def _set_norm_cache(model, enabled: bool) -> None:
    for module in model.modules():
        if hasattr(module, '_cached_edge_index'):
            module.cached = enabled
            module._cached_edge_index = None
            module._cached_adj_t = None


def train_model_cached_norm(data, train_mask, *, device, seed, epochs, hidden_channels,
                            learning_rate=0.01, weight_decay=5e-4, dropout=0.0, model_arch='gcn'):
    """common.train_model with the fixed-graph GCN normalisation cached while training."""
    set_deterministic_seed(seed)
    model = new_model(data, hidden_channels, dropout=dropout, model_arch=model_arch).to(device)
    _set_norm_cache(model, True)
    working_data = copy.deepcopy(data).to(device)
    mask = train_mask.to(device)
    if not mask.any():
        raise ValueError('cannot train a backend model with an empty train mask')
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(working_data.x, working_data.edge_index)
        loss = functional.cross_entropy(logits[mask], working_data.y[mask])
        loss.backward()
        optimizer.step()
    _set_norm_cache(model, False)
    return model.cpu()


@contextmanager
def cached_norm_training(backend):
    """Route the backend's cold retrain through train_model_cached_norm for one build."""
    module = sys.modules[type(backend)._retrain_target.__module__]
    original = module.train_model
    module.train_model = train_model_cached_norm
    try:
        yield
    finally:
        module.train_model = original


def prepare_deltacache(backend, requests) -> None:
    if requests[0].step < 4 or not isinstance(backend._cold_tensor_digests, deltacache_coordinator.DeltaCacheTensorDigests):
        backend._cold_tensor_digests = deltacache_coordinator.DeltaCacheTensorDigests()


def build_deltacache(backend, context, view, request):
    with cached_norm_training(backend):
        return native.build_cold_prefix_candidate(backend, context, view, request)


def worker_main(connection, backend_blob, device_text, threads):
    torch_, pilot = native.torch, native.pilot
    trace = None
    try:
        torch_.set_num_threads(threads)
        backend = native.pickle.loads(backend_blob)
        backend.device = torch_.device(device_text)
        torch_.cuda.set_device(backend.device)
        torch_.ones(1, device=backend.device).sum().item()
        service = pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
        connection.send(('ready', os.getpid()))
        while True:
            operation, payload = connection.recv()
            if operation == 'close':
                return
            if operation == 'profile_start':  # resource diagnostics only (profiled_pool protocol)
                if trace is not None:
                    raise ValueError('Profile already running')
                from deltacache.execution.gpu_telemetry import DeviceTrace
                trace = DeviceTrace(Path(payload), True).start()
                connection.send(('profile_started', os.getpid()))
                continue
            if operation == 'profile_stop':
                if trace is None:
                    raise ValueError('No active profile')
                trace.stop()
                trace = None
                connection.send(('profile_stopped', os.getpid()))
                continue
            if operation != 'load':
                raise ValueError(operation)
            started = time.perf_counter_ns()
            context, view, mode, requests = native.pickle.loads(payload)
            if mode in ('native', 'native_compact') and requests[0].step < 4:
                backend._cold_tensor_digests = None
            if mode in DELTACACHE_MODES:
                prepare_deltacache(backend, requests)
            if mode in ('native_compact', *DELTACACHE_MODES):
                view = native.unpack_cold_view(backend, view)
            connection.send(('loaded', time.perf_counter_ns() - started))
            operation, _ = connection.recv()
            if operation != 'go':
                raise ValueError(operation)
            for request in requests:
                pilot.sync(backend.device)
                torch_.cuda.reset_peak_memory_stats(backend.device)
                started = time.perf_counter_ns()
                if mode in ('native', 'native_compact', DELTACACHE_NO_NORM_CACHE_MODE):
                    result = native.build_cold_prefix_candidate(backend, context, view, request)
                elif mode == DELTACACHE_MODE:
                    result = build_deltacache(backend, context, view, request)
                elif mode in ('parallel', 'prefix_parallel'):
                    owner, model, _ = backend.retrain_owner(view, request)
                    result = dict(request_id=request.request_id, target=request.target_node, owner=owner,
                                  base_version=view.shard_versions[owner], model=model.cpu())
                    if mode == 'parallel':
                        view = service._logical_successor(view, replace(request, step=view.step), owner, model)
                else:
                    result = service._build_candidate_from_view(context, request, view)
                pilot.sync(backend.device)
                compute_ns = time.perf_counter_ns() - started
                packed = native.pickle.dumps(result, protocol=native.pickle.HIGHEST_PROTOCOL)
                # Peak reserved device memory and resident set size are host-side reads (no sync).
                row = dict(step=request.step, device=device_text, pid=os.getpid(), compute_ns=compute_ns,
                           peak_allocated_bytes=torch_.cuda.max_memory_allocated(backend.device),
                           peak_reserved_bytes=torch_.cuda.max_memory_reserved(backend.device),
                           rss_after_build_bytes=rss_bytes(), result_bytes=len(packed))
                connection.send(('result', request.step, packed, row))
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if trace is not None:
            try:
                trace.stop()
            except Exception:
                pass
        connection.close()


def _spawn(pool, backend, devices, threads) -> None:
    """NativePool.__init__ with the deltacache-capable worker."""
    pool.transport_backend = backend
    pool.workers, pool.cache, pool.rows = [], {}, []
    pool.pending = set()
    pool.transferred_bytes = 0
    context = native.mp.get_context('spawn')
    blob = native.pickle.dumps(backend, protocol=native.pickle.HIGHEST_PROTOCOL)
    try:
        for device in devices:
            parent, child = context.Pipe()
            process = context.Process(target=worker_main, args=(child, blob, device, threads))
            process.start()
            child.close()
            pool.workers.append((process, parent))
        for _, connection in pool.workers:
            pool.receive(connection, 'ready')
    except BaseException:
        pool.close()
        raise


class DeltaCacheSharedPool(PipelinePool, VisiblePool):
    """shared_pool.SharedPool with deltacache-capable workers (and profiled_pool's profiling protocol)."""

    def __init__(self, backend, devices, threads):
        _spawn(self, backend, devices, threads)

    def start_profile(self, directory) -> None:
        if getattr(self, 'busy', None):
            raise RuntimeError('Pool must drain before profiling')
        for process, connection in self.workers:
            connection.send(('profile_start', str(Path(directory) / f'worker_{process.pid}.trace.json')))
        for _, connection in self.workers:
            self.receive(connection, 'profile_started')

    def stop_profile(self) -> None:
        if getattr(self, 'busy', None):
            raise RuntimeError('Pool must drain before ending profiling')
        for _, connection in self.workers:
            connection.send(('profile_stop', None))
        for _, connection in self.workers:
            self.receive(connection, 'profile_stopped')


class DeltaCacheConfirmationPool(PipelinePool, LaunchReadyPool):
    """end_to_end.ConfirmationPool with deltacache-capable workers."""

    def __init__(self, backend, devices, threads):
        _spawn(self, backend, devices, threads)
