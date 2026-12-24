"""Common outer driver for W/P and exogenous-arrival experiments.

Only arrived requests are passed to either method. There is no artificial wait
to fill a window. D3 folding remains every four committed requests regardless
of admission window size or a partial final batch. This is a parameter adapter;
results are not relabelled as runs of the original fixed-window driver.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import time

from deltacache.execution import cold_prefix_pool as native
from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache

common, pilot = native.common, native.pilot


@dataclass(frozen=True)
class ArrivalGate:
    offsets_ns: tuple[int, ...]

    def __post_init__(self):
        if (not self.offsets_ns or any(isinstance(x, bool) or not isinstance(x, int) or x < 0
                                      for x in self.offsets_ns)
                or tuple(sorted(self.offsets_ns)) != self.offsets_ns):
            raise ValueError('Nonempty sorted integer arrival offsets required')

    def arrived(self, elapsed_ns: int) -> int:
        return bisect_right(self.offsets_ns, elapsed_ns)

    def visible(self, cursor: int, elapsed_ns: int, window: int) -> int:
        return min(window, max(0, self.arrived(elapsed_ns) - cursor))


def owner_jobs(backend, view, requests):
    """Extend the original owner-chain grouping without changing its rule."""
    if len({r.target_node for r in requests}) != len(requests):
        raise ValueError('Repeated target in visible window')
    grouped = {}
    for offset in range(0, len(requests), 4):
        for job in pilot.owner_jobs(backend, view, requests[offset:offset + 4]):
            owner = backend.owner_shard(view, job[0].target_node)
            grouped.setdefault(owner, []).extend(job)
    return list(grouped.values())


def execute(backend, parent, requests, queries, arm: str, pool, *, window: int = 4,
            method: str = 'full', arrival_offsets_ns=None, reference=None,
            stream_output_hashes: bool = False,
            clock_ns=time.perf_counter_ns, sleep=time.sleep) -> dict:
    if (arm not in ('legacy_parallel', 'method') or method not in ('full', 'no_new')
            or isinstance(window, bool) or window not in (1, 2, 4, 8)
            or not requests or [r.step for r in requests] != list(range(len(requests)))
            or pool.pending or pool.cache):
        raise ValueError('Invalid visible execution configuration or undrained pool')
    is_method = arm == 'method'
    if backend.config.reuse_owner_predictions != is_method:
        raise ValueError('Baseline prediction reuse must remain disabled')
    arrivals = None if arrival_offsets_ns is None else ArrivalGate(tuple(arrival_offsets_ns))
    if arrivals is not None and len(arrivals.offsets_ns) != len(requests):
        raise ValueError('Arrival and request counts differ')
    pool.eager_start = is_method and method == 'full'
    service = (TransactionalColdPrefixDeltaCache(backend, auto_publish_query_cache=False,
                                                reuse_commit_view=method == 'full') if is_method
               else pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False))
    phases, prefixes, outputs, timeline, streamed_hashes = [], [], [], [], []
    folds = 0

    def measure(step, phase, function):
        phase_start = clock_ns() - started
        result, elapsed = common.timed(backend, function)
        phases.append(dict(step=step, phase=phase, duration_ns=elapsed,
                          start_ns=phase_start, end_ns=clock_ns() - started))
        return result

    common.sync(backend)
    started = clock_ns()
    backend.reset_prediction_cache()
    pool.transport_backend._cold_tensor_digests = None
    state = measure(-1, 'state_init', lambda: service.initial_state(parent,
        dataset_sha256=parent.data._e1_dataset_sha256) if is_method else backend.clone_state(parent))
    if is_method:
        measure(-1, 'prediction_cache_init', lambda: backend.ensemble_output(service.logical_state_view(state)))
    cursor = 0
    while cursor < len(requests):
        elapsed = clock_ns() - started
        count = min(window, len(requests) - cursor) if arrivals is None else arrivals.visible(cursor, elapsed, window)
        if not count:
            delay = max(0, arrivals.offsets_ns[cursor] - elapsed)
            wait_started = clock_ns()
            sleep(delay / 1e9)
            phases.append(dict(step=cursor, phase='idle_for_arrival', duration_ns=clock_ns() - wait_started))
            continue
        # No service/backend/pool method receives the unarrived suffix.
        batch = requests[cursor:cursor + count]
        admitted_ns = clock_ns() - started
        if arrivals is not None and any(arrivals.offsets_ns[r.step] > admitted_ns for r in batch):
            raise RuntimeError('Request exposed before arrival')
        if is_method:
            views = measure(cursor, 'prefix_planning', lambda: service.prepare_visible_batch(state, batch, window=window))
            context = native.ColdPrefixContext.from_state(state)
            measure(cursor, 'transfer_dispatch', lambda: pool.start_prepared(context, views, batch, 'native_compact'))
        else:
            jobs = measure(cursor, 'owner_chain_planning', lambda: owner_jobs(backend, state, batch))
            measure(cursor, 'transfer_dispatch', lambda: pool.start_window(None, state, 'parallel', jobs))
        for request in batch:
            result = measure(request.step, 'worker_wait', lambda: pool.get(request.step))
            received_ns = clock_ns() - started
            if is_method:
                transition = measure(request.step, 'validate_encode_commit_ensemble',
                    lambda: service.apply_prefix_candidate(state, request, result))
                state, output = transition.next_state, transition.output
            else:
                state = measure(request.step, 'commit', lambda: pilot.advance_owner(service, state, request, result))
                output = measure(request.step, 'ensemble', lambda: backend.ensemble_output(state))
            commit_ns = clock_ns() - started
            groups = measure(request.step, 'materialize_serve', lambda: tuple(
                native.np.ascontiguousarray(output.probabilities[native.np.asarray(nodes, dtype=native.np.int64)]).copy()
                for nodes in queries[request.step]))
            served_ns = clock_ns() - started
            if stream_output_hashes:
                # Bounded memory for large/long traces. Hash work is included
                # for both arms and its phase is saved; old defaults retain
                # arrays and hash outside the measured loop as before.
                streamed_hashes.append(measure(request.step, 'output_hash', lambda: dict(
                    output=pilot.probability_output_sha256(output.probabilities),
                    queries=[pilot.probability_output_sha256(q) for q in groups])))
            else:
                outputs.append((output.probabilities, groups))
            arrival = None if arrivals is None else arrivals.offsets_ns[request.step]
            timeline.append(dict(step=request.step, arrival_ns=arrival, admitted_ns=admitted_ns,
                batch_size=count, candidate_received_ns=received_ns, commit_output_ready_ns=commit_ns,
                query_complete_ns=served_ns, queue_wait_ns=None if arrival is None else admitted_ns-arrival,
                commit_latency_ns=None if arrival is None else commit_ns-arrival,
                query_latency_ns=None if arrival is None else served_ns-arrival,
                arrived_uncommitted_after_query=(None if arrivals is None else
                    arrivals.arrived(served_ns) - request.step - 1)))
            if reference is not None:
                current = service.logical_state_view(state) if is_method else state
                observed = dict(state=pilot.backend_state_fingerprint(current),
                    output=pilot.probability_output_sha256(output.probabilities),
                    queries=[pilot.probability_output_sha256(q) for q in groups])
                if observed != reference[request.step]:
                    raise RuntimeError(f'Visible-prefix mismatch {arm} step{request.step}')
                prefixes.append(dict(step=request.step, observed=observed, match=True))
            if is_method and len(state.overlays) == 4:
                state = measure(request.step, 'fold', lambda: service.fold(state))
                folds += 1
        if pool.pending or pool.cache:
            raise RuntimeError('Admitted window did not drain')
        cursor += count
    common.sync(backend)
    elapsed = clock_ns() - started
    current = service.logical_state_view(state) if is_method else state
    prediction = getattr(backend, '_owner_prediction_cache', None)
    digests = getattr(backend, '_cold_tensor_digests', None)
    return dict(elapsed_ns=elapsed, phases=phases, prefixes=prefixes, timeline=timeline,
        window=window, method=method, arm=arm, folds=folds,
        loop_start_monotonic_ns=started, stream_output_hashes=stream_output_hashes,
        constructed=len(requests), validated_candidates=len(requests) if is_method else 0,
        realized_reuse=len(requests) if is_method else 0, invalid_fallback=0,
        invalidated_candidates=0, unused_candidates=0, cancelled_candidates=0,
        route_scope='Completed cold-plain run only; an invalid candidate raises and fails the run',
        prediction_cache_bytes=getattr(prediction,'payload_bytes',0),
        digest_snapshot_bytes=getattr(digests,'snapshot_bytes',0),
        final_live_overlays=len(state.overlays) if is_method else 0,
        final_state=pilot.backend_state_fingerprint(current),
        output_hashes=streamed_hashes if stream_output_hashes else [dict(output=pilot.probability_output_sha256(p),
            queries=[pilot.probability_output_sha256(q) for q in groups]) for p, groups in outputs],
        timing_scope='Parameterized outer driver; idle arrival waits and four-commit folds included; audit is separate')
