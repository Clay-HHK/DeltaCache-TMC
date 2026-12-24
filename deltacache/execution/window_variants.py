#!/usr/bin/env python3
"""Fixed-window driver variants that remove one component of the speculative path at a time."""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution.launch_ready_pool import LaunchReadyPool
from deltacache.core import cold_prefix, compact_prefix
from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache

pilot, common = native.pilot, native.common


@dataclass(frozen=True)
class Options:
    prefix: bool = True
    prediction: bool = True
    resident: bool = True
    context: bool = True
    launch: bool = True


OPTIONS = {
    'full': Options(),
    'no_prefix': Options(prefix=False),
    'no_prediction': Options(prediction=False),
    'no_resident': Options(resident=False),
    'no_new': Options(context=False, launch=False),
}
ARMS = tuple(OPTIONS)
DEVELOPMENT_SEEDS = (41169, 43149, 56930)


class UncachedDigests:
    """Same digest schema, always recomputed from actual current bytes."""
    hits = 0
    snapshot_bytes = 0

    def __init__(self) -> None:
        self.misses = 0

    def digest(self, role: object, tensor: object) -> str:
        self.misses += 1
        return cold_prefix.tensor_digest(tensor)


@contextmanager
def digest_policy(reuse: bool):
    """Scoped to a synchronous coordinator call or one isolated worker job."""
    if reuse:
        yield
        return
    previous = cold_prefix.backend_digests, compact_prefix.backend_digests

    def uncached(backend):
        cache = getattr(backend, '_cold_tensor_digests', None)
        if not isinstance(cache, UncachedDigests):
            cache = backend._cold_tensor_digests = UncachedDigests()
        return cache

    cold_prefix.backend_digests = compact_prefix.backend_digests = uncached
    try:
        yield
    finally:
        cold_prefix.backend_digests, compact_prefix.backend_digests = previous


def worker_main(connection, backend_blob: bytes, device_text: str, threads: int) -> None:
    """Identical train/ACK/result protocol, with a no-resident ablation mode."""
    torch = common.torch
    try:
        torch.set_num_threads(threads)
        backend = native.pickle.loads(backend_blob)
        backend.device = torch.device(device_text)
        torch.cuda.set_device(backend.device)
        torch.ones(1, device=backend.device).sum().item()
        service = pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
        connection.send(('ready', os.getpid()))
        while True:
            operation, payload = connection.recv()
            if operation == 'close':
                return
            if operation != 'load':
                raise ValueError(operation)
            started = time.perf_counter_ns()
            context, view, mode, requests = native.pickle.loads(payload)
            if mode not in ('native', 'native_compact', 'native_no_resident', 'full'):
                raise ValueError('Unsupported ablation worker mode: ' + mode)
            if requests[0].step < 4:
                backend._cold_tensor_digests = None
            with digest_policy(mode != 'native_no_resident'):
                if mode == 'native_compact':
                    view = native.unpack_cold_view(backend, view)
                connection.send(('loaded', time.perf_counter_ns() - started))
                operation, _ = connection.recv()
                if operation != 'go':
                    raise ValueError(operation)
                for request in requests:
                    pilot.sync(backend.device)
                    torch.cuda.reset_peak_memory_stats(backend.device)
                    started = time.perf_counter_ns()
                    result = (native.build_cold_prefix_candidate(backend, context, view, request)
                              if mode.startswith('native') else
                              service._build_candidate_from_view(context, request, view))
                    pilot.sync(backend.device)
                    compute_ns = time.perf_counter_ns() - started
                    packed = native.pickle.dumps(result, protocol=native.pickle.HIGHEST_PROTOCOL)
                    cache = getattr(backend, '_cold_tensor_digests', None)
                    row = dict(step=request.step, device=device_text, pid=os.getpid(),
                        compute_ns=compute_ns, result_bytes=len(packed),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(backend.device),
                        digest_cache_hits=getattr(cache, 'hits', 0),
                        digest_cache_misses=getattr(cache, 'misses', 0),
                        digest_snapshot_bytes=getattr(cache, 'snapshot_bytes', 0))
                    connection.send(('result', request.step, packed, row))
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class AblationPool(LaunchReadyPool):
    def __init__(self, backend, devices: list[str], threads: int):
        self.transport_backend = backend
        self.workers, self.cache, self.rows = [], {}, []
        self.pending = set()
        self.transferred_bytes = 0
        context = native.mp.get_context('spawn')
        blob = native.pickle.dumps(backend, protocol=native.pickle.HIGHEST_PROTOCOL)
        try:
            for device in devices:
                parent, child = context.Pipe()
                process = context.Process(target=worker_main, args=(child, blob, device, threads))
                process.start()
                child.close()
                self.workers.append((process, parent))
            for _, connection in self.workers:
                self.receive(connection, 'ready')
        except BaseException:
            self.close()
            raise


def execute(backend, parent, requests, queries, arm: str, pool, reference=None) -> dict:
    options = OPTIONS[arm]
    if (not requests or len(requests) % 4 or pool.pending or pool.cache or
            backend.config.reuse_owner_predictions != options.prediction):
        raise ValueError('Requires complete W4 batches, a drained pool, and matching cache setting')
    pool.eager_start = options.launch
    service_type = (TransactionalColdPrefixDeltaCache if options.context
                    else cold_prefix.ColdPrefixDeltaCache)
    service = service_type(backend, auto_publish_query_cache=False)
    phases, prefixes, outputs = [], [], []
    counts = dict(built=0, candidate=0, fresh_direct=0, invalid_fallback=0, folds=0)

    def measure(step, phase, function):
        result, elapsed = common.timed(backend, function)
        phases.append(dict(step=step, phase=phase, duration_ns=elapsed))
        return result

    def first_owner_commit(state, request, candidate):
        # Reuse a view only inside this one synchronous transition. No value
        # escapes to the next prefix, even after validation/commit failure.
        with service._single_view(state) if options.context else nullcontext():
            if candidate is None:
                counts['fresh_direct'] += 1
                return service.apply_fresh(state, request, route=pilot.CommitRoute.FRESH_DIRECT)
            resolved = service._resolve_candidate_context(state, request, candidate)
            if resolved.check.verdict.value == 'VALID':
                counts['candidate'] += 1
                return service._commit_candidate(state, request, candidate, resolved)
            counts['invalid_fallback'] += 1
            return service.apply_fresh(state, request, route=pilot.CommitRoute.FRESH_INVALID)

    common.sync(backend)
    started = time.perf_counter_ns()
    backend.reset_prediction_cache()
    backend._cold_tensor_digests = None
    pool.transport_backend._cold_tensor_digests = None
    with digest_policy(options.resident):
        state = measure(-1, 'state_init', lambda: service.initial_state(
            parent, dataset_sha256=parent.data._e1_dataset_sha256))
        measure(-1, 'prediction_cache_init', lambda: backend.ensemble_output(
            service.logical_state_view(state)))
        for offset in range(0, len(requests), 4):
            batch = requests[offset:offset + 4]
            if options.prefix:
                views = measure(offset, 'prefix_planning', lambda: service.prepare_prefix_batch(state, batch))
                scheduled, context = batch, native.ColdPrefixContext.from_state(state)
                mode = 'native_compact' if options.resident else 'native_no_resident'
            else:
                plan = measure(offset, 'first_owner_planning', lambda: service.plan_batch(state, batch))
                scheduled = tuple(p.request for p in plan.requests
                    if p.disposition is pilot.BatchDisposition.ELIGIBLE_CANDIDATE)
                current = measure(offset, 'first_owner_view', lambda: service.logical_state_view(state))
                views, context, mode = (current,) * len(scheduled), state, 'full'
            scheduled_steps = {r.step for r in scheduled}
            if scheduled:
                measure(offset, 'transfer_dispatch', lambda: pool.start_prepared(context, views, scheduled, mode))
                counts['built'] += len(scheduled)
            for request in batch:
                result = (measure(request.step, 'worker_wait', lambda: pool.get(request.step))
                          if request.step in scheduled_steps else None)
                if options.prefix:
                    transition = measure(request.step, 'validate_encode_commit_ensemble',
                        lambda: service.apply_prefix_candidate(state, request, result))
                    counts['candidate'] += 1
                else:
                    transition = measure(request.step, 'first_owner_transition',
                        lambda: first_owner_commit(state, request, result))
                state, output = transition.next_state, transition.output
                groups = measure(request.step, 'materialize_serve', lambda: tuple(
                    native.np.ascontiguousarray(output.probabilities[native.np.asarray(nodes, dtype=native.np.int64)]).copy()
                    for nodes in queries[request.step]))
                outputs.append((output.probabilities, groups))
                if reference is not None:
                    observed = dict(state=pilot.backend_state_fingerprint(service.logical_state_view(state)),
                        output=pilot.probability_output_sha256(output.probabilities),
                        queries=[pilot.probability_output_sha256(q) for q in groups])
                    if observed != reference[request.step]:
                        raise RuntimeError(f'Prefix mismatch {arm} {request.step}')
                    prefixes.append(dict(step=request.step, route=transition.route.value,
                        observed=observed, match=True))
            if pool.pending or pool.cache:
                raise RuntimeError('Unconsumed worker result')
            state = measure(batch[-1].step, 'fold', lambda: service.fold(state))
            counts['folds'] += 1
    common.sync(backend)
    elapsed = time.perf_counter_ns() - started
    prediction = getattr(backend, '_owner_prediction_cache', None)
    digests = getattr(backend, '_cold_tensor_digests', None)
    return dict(elapsed_ns=elapsed, phases=phases, prefixes=prefixes, **counts,
        final_state=pilot.backend_state_fingerprint(service.logical_state_view(state)),
        output_hashes=[dict(output=pilot.probability_output_sha256(p),
            queries=[pilot.probability_output_sha256(q) for q in groups]) for p, groups in outputs],
        model_evaluations=(prediction.model_evaluations if prediction is not None
                           else (len(requests) + 1) * backend.active_shard_count),
        model_evaluations_kind='cache counter' if prediction is not None else 'derived full evaluations',
        prediction_cache_bytes=getattr(prediction, 'payload_bytes', 0),
        digest_snapshot_bytes=getattr(digests, 'snapshot_bytes', 0),
        digest_cache_hits=getattr(digests, 'hits', 0),
        digest_cache_misses=getattr(digests, 'misses', 0),
        digest_stats_scope='coordinator only; worker cumulative counters are in worker rows')
