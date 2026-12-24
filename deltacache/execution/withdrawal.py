"""Pre-commit request withdrawal: measured speculative waste for both arms.

A withdrawn request is fixed before execution by an outcome-independent seeded
draw and becomes known only when the coordinator reaches it. Both arms plan the
visible window assuming every visible request commits; neither sees the future
withdrawal. The locked visible driver and the original baseline are unchanged.

Validators for the method arm:
  prefix       the unchanged cold-prefix header (binds step and deleted prefix)
  owner_scope  same header without step/deleted_prefix; the owner's training
               inputs, version, history, seed and config remain bound
The baseline keeps its original owner/base-version binding. Every committed
prefix is checked against a fresh oracle of the committed (renumbered) stream.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import time

import numpy as np

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import visible_window_driver as visible
from deltacache.core import cold_prefix as cp
from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache

common, pilot = native.common, native.pilot
NAMESPACE = 'deltacache-r2-withdrawal/20260929/v1'
RELAXED_KEYS = ('step', 'deleted_prefix')


def withdrawal_draws(label: str, count: int) -> np.ndarray:
    """One uniform draw per request; sets for larger p contain those for smaller p."""
    seed = int.from_bytes(hashlib.sha256((NAMESPACE + '/' + label).encode()).digest()[:8], 'big')
    return np.random.Generator(np.random.PCG64(seed)).random(count)


def withdrawn(label: str, count: int, probability: float) -> frozenset:
    if not 0 <= probability < 1:
        raise ValueError('Withdrawal probability must be in [0, 1)')
    return frozenset(int(i) for i in np.flatnonzero(withdrawal_draws(label, count) < probability))


def committed_stream(requests, queries, aborted):
    """Committed requests renumbered in order, with their original queries."""
    kept = [r for r in requests if r.step not in aborted]
    base = requests[0].step
    return (tuple(replace(r, step=base + i) for i, r in enumerate(kept)),
            tuple(queries[r.step] for r in kept))


def _owner_scope(header: bytes) -> dict:
    value = json.loads(header)
    for key in RELAXED_KEYS:
        value.pop(key)
    return value


def resolve_owner_scope(backend, context, current, request, candidate):
    cp.require_cold_plain(backend)
    if (not isinstance(candidate, cp.ColdPrefixCandidate)
            or hashlib.sha256(candidate.header + candidate.model_payload).hexdigest() != candidate.sha256):
        raise cp.D3ProtocolError('Cold candidate payload integrity failure')
    if _owner_scope(candidate.header) != _owner_scope(cp._header(backend, context, current, request)):
        return cp.D3DependencyCheck(cp.DependencyVerdict.INVALID, 'owner read set changed'), None
    owner = backend.owner_shard(current, request.target_node)
    try:
        model, = cp.decode_base_models(candidate.model_payload, (current.shard_models[owner],))
    except (cp.D3CanonicalError, TypeError, ValueError) as error:
        raise cp.D3ProtocolError('Cold candidate model payload is malformed') from error
    return cp.D3DependencyCheck(cp.DependencyVerdict.VALID, 'owner training inputs match'), model


class WithdrawalColdPrefix(TransactionalColdPrefixDeltaCache):
    def __init__(self, backend, *, validator: str, **kwargs):
        if validator not in ('prefix', 'owner_scope'):
            raise ValueError('Unknown validator')
        self.validator = validator
        super().__init__(backend, **kwargs)

    def route_prefix_candidate(self, state, request, candidate):
        if self.validator == 'prefix':
            return super().route_prefix_candidate(state, request, candidate)
        with self._single_view(state):
            current = self.logical_state_view(state)
            check, model = resolve_owner_scope(self.backend, cp.ColdPrefixContext.from_state(state),
                                               current, request, candidate)
            if check.verdict is not cp.DependencyVerdict.VALID:
                return check, self.apply_fresh(state, request, route=cp.CommitRoute.FRESH_INVALID)
            owner = self.backend.owner_shard(current, request.target_node)
            delta = cp.parameter_delta_from_models(current.shard_models[owner], model,
                                                   self._delta_header(state, current, request, owner))
            return check, self.apply_candidate(state, request, delta)


def _baseline_binding(backend, state, request, result) -> bool:
    owner = backend.owner_shard(state, request.target_node)
    return (result['request_id'], result['target'], result['owner'], result['base_version']) == (
        request.request_id, request.target_node, owner, state.shard_versions[owner])


def execute(backend, parent, requests, queries, arm: str, pool, *, aborted=frozenset(),
            window: int = 4, method: str = 'no_new', validator: str = 'prefix',
            arrival_offsets_ns=None, reference=None, clock_ns=time.perf_counter_ns, sleep=time.sleep) -> dict:
    aborted = frozenset(aborted)
    if (arm not in ('legacy_parallel', 'method') or method not in ('full', 'no_new')
            or window not in (1, 2, 4, 8) or not requests
            or [r.step for r in requests] != list(range(len(requests)))
            or not aborted <= set(range(len(requests))) or len(aborted) == len(requests)
            or (arm == 'legacy_parallel' and validator != 'prefix') or pool.pending or pool.cache):
        raise ValueError('Invalid withdrawal execution configuration or undrained pool')
    is_method = arm == 'method'
    if backend.config.reuse_owner_predictions != is_method:
        raise ValueError('Baseline prediction reuse must remain disabled')
    arrivals = None if arrival_offsets_ns is None else visible.ArrivalGate(tuple(arrival_offsets_ns))
    pool.eager_start = is_method and method == 'full'
    service = (WithdrawalColdPrefix(backend, validator=validator, auto_publish_query_cache=False,
                                    reuse_commit_view=method == 'full') if is_method
               else pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False))
    phases, prefixes, hashes, timeline, roles = [], [], [], [], []
    counts = dict(constructed=0, realized_reuse=0, invalidated_candidates=0, cancelled_candidates=0)
    folds = 0

    def measure(step, phase, function):
        result, elapsed = common.timed(backend, function)
        phases.append(dict(step=step, phase=phase, duration_ns=elapsed))
        return result

    common.sync(backend)
    started = clock_ns()
    backend.reset_prediction_cache()
    pool.transport_backend._cold_tensor_digests = None
    state = measure(-1, 'state_init', lambda: service.initial_state(parent,
        dataset_sha256=parent.data._e1_dataset_sha256) if is_method else backend.clone_state(parent))
    if is_method:
        measure(-1, 'prediction_cache_init', lambda: backend.ensemble_output(service.logical_state_view(state)))
    base = (service.logical_state_view(state) if is_method else state).step
    cursor = committed = 0
    while cursor < len(requests):
        elapsed = clock_ns() - started
        count = min(window, len(requests) - cursor) if arrivals is None else arrivals.visible(cursor, elapsed, window)
        if not count:
            wait_started = clock_ns()
            sleep(max(0, arrivals.offsets_ns[cursor] - elapsed) / 1e9)
            phases.append(dict(step=cursor, phase='idle_for_arrival', duration_ns=clock_ns() - wait_started))
            continue
        batch = requests[cursor:cursor + count]
        # Planning assumes every visible request commits; withdrawal is unknown.
        planned = tuple(replace(r, step=base + committed + i) for i, r in enumerate(batch))
        admitted_ns = clock_ns() - started
        first_row = len(pool.rows)
        if is_method:
            views = measure(cursor, 'prefix_planning', lambda: service.prepare_visible_batch(state, planned, window=window))
            context = native.ColdPrefixContext.from_state(state)
            measure(cursor, 'transfer_dispatch', lambda: pool.start_prepared(context, views, planned, 'native_compact'))
        else:
            jobs = measure(cursor, 'owner_chain_planning', lambda: visible.owner_jobs(backend, state, planned))
            measure(cursor, 'transfer_dispatch', lambda: pool.start_window(None, state, 'parallel', jobs))
        counts['constructed'] += len(planned)
        window_roles = {}
        for original, plan in zip(batch, planned):
            result = measure(original.step, 'worker_wait', lambda: pool.get(plan.step))
            if original.step in aborted:
                counts['cancelled_candidates'] += 1
                window_roles[plan.step] = 'cancelled'
                timeline.append(dict(step=original.step, withdrawn=True, batch_size=count, admitted_ns=admitted_ns))
                continue
            actual = replace(original, step=base + committed)
            if is_method:
                check, transition = measure(original.step, 'validate_route_commit',
                    lambda: service.route_prefix_candidate(state, actual, result))
                valid = check.verdict is cp.DependencyVerdict.VALID
                if not valid:
                    phases[-1]['phase'] = 'fallback_fresh'
                state, output = transition.next_state, transition.output
            else:
                valid = _baseline_binding(backend, state, actual, result)
                if valid:
                    state = measure(original.step, 'commit', lambda: pilot.advance_owner(service, state, actual, result))
                else:
                    state = measure(original.step, 'fallback_fresh', lambda: backend.fresh_unlearn(state, actual).next_state)
                output = measure(original.step, 'ensemble', lambda: backend.ensemble_output(state))
            counts['realized_reuse' if valid else 'invalidated_candidates'] += 1
            window_roles[plan.step] = 'reused' if valid else 'invalidated'
            groups = tuple(native.np.ascontiguousarray(output.probabilities[native.np.asarray(nodes, dtype=native.np.int64)]).copy()
                           for nodes in queries[original.step])
            observed = dict(output=pilot.probability_output_sha256(output.probabilities),
                            queries=[pilot.probability_output_sha256(q) for q in groups])
            hashes.append(observed)
            served_ns = clock_ns() - started
            arrival = None if arrivals is None else arrivals.offsets_ns[original.step]
            timeline.append(dict(step=original.step, withdrawn=False, committed_step=actual.step,
                batch_size=count, admitted_ns=admitted_ns, query_complete_ns=served_ns, arrival_ns=arrival,
                query_latency_ns=None if arrival is None else served_ns - arrival, reused=valid))
            if reference is not None:
                current = service.logical_state_view(state) if is_method else state
                full = dict(state=pilot.backend_state_fingerprint(current), **observed)
                if full != reference[committed]:
                    raise RuntimeError(f'Withdrawal prefix mismatch {arm}/{validator} step{original.step}')
                prefixes.append(dict(step=actual.step, observed=full, match=True))
            committed += 1
            if is_method and len(state.overlays) == 4:
                state = measure(original.step, 'fold', lambda: service.fold(state))
                folds += 1
        if pool.pending or pool.cache:
            raise RuntimeError('Admitted window did not drain')
        # Planned step numbers repeat across windows after a withdrawal, so
        # worker rows are attributed within their own window only.
        for row in pool.rows[first_row:]:
            roles.append(dict(role=window_roles[row['step']], compute_ns=row['compute_ns'], step=row['step']))
        cursor += count
    common.sync(backend)
    elapsed = clock_ns() - started
    current = service.logical_state_view(state) if is_method else state
    worker = lambda names: sum(r['compute_ns'] for r in roles if r['role'] in names) / 1e9
    return dict(elapsed_ns=elapsed, arm=arm, method=method, validator=validator, window=window,
        submitted=len(requests), withdrawn=sorted(aborted), committed=committed, folds=folds, **counts,
        worker_rows=len(roles), total_worker_seconds=worker(('reused', 'invalidated', 'cancelled')),
        wasted_worker_seconds=worker(('invalidated', 'cancelled')),
        invalidated_worker_seconds=worker(('invalidated',)), cancelled_worker_seconds=worker(('cancelled',)),
        coordinator_fallback_seconds=sum(p['duration_ns'] for p in phases if p['phase'] == 'fallback_fresh') / 1e9,
        phases=phases, prefixes=prefixes, timeline=timeline, worker_roles=roles,
        final_state=pilot.backend_state_fingerprint(current), output_hashes=hashes,
        scope='Seeded pre-commit withdrawal; waste = worker compute of cancelled or invalidated candidates')
