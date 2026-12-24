"""Sliding-window driver for DeltaCache and parallel reference execution.

Admission keeps at most `window` arrived, uncommitted requests visible, the
same visibility budget as the batch driver in visible_window_driver.py. The
difference is when a slot is refilled: as soon as the head request commits
(or is revealed withdrawn), instead of after the whole admitted window has
drained. Worker training therefore overlaps coordinator validation, commit,
fold and query serving, and a request arriving mid-window is admitted without
waiting for the window to finish.

Arms
  legacy_parallel  original owner-chain rule, no speculation. A request is
                   dispatched only when no earlier uncommitted request of its
                   owner is dispatched; queued same-owner requests form one
                   serial chain job on the committed-state snapshot. Original
                   worker code, owner/base-version check and full ensemble.
  method           cold-prefix candidate for every admitted request, built on
                   the projected prefix view; commit through the validator
                   ('prefix' or 'owner_scope') or the owner-version timing
                   control ('counter'); fresh fallback when invalid.
                   `same_owner` isolates same-owner speculation: 'parallel'
                   (the method) dispatches every admitted request at once;
                   'chain' waits until every earlier uncommitted request of
                   the same owner has returned its build, the owner-chain
                   dependency rule; 'commit' waits until they have committed.
                   Candidates are byte-identical across the three; only their
                   dispatch time differs. `coordinator='pipeline'` switches the
                   method's coordinator to the exact fast paths of
                   coordinator_base.py (identical values, fewer copies/hashes).
                   `coordinator='deltacache'` adds deltacache_coordinator.py and the deltacache_compact
                   worker mode of build_worker.py (identical values);
                   'deltacache_no_norm_cache' is the same without cached normalization.

Withdrawals are outcome-independent and revealed only when the request reaches
the head of the commit order. Later requests admitted after that point are
planned on the corrected prefix in both arms. With `repair`, already
dispatched later work whose planning key changed is rebuilt at once instead of
being discovered invalid at its own commit. All discarded builds are counted.
The committed trajectory is checked against a fresh oracle of the committed
stream. Only the registered cold plain backend is supported.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import time

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import visible_window_driver as visible
from deltacache.execution import withdrawal as withdrawal
from deltacache.execution.owner_counter import CounterColdPrefix
from deltacache.execution import coordinator_base
from deltacache.execution import deltacache_coordinator
from deltacache.core import cold_prefix as cp
from deltacache.state.backends.grapheraser import normalized_shard_history

common, pilot = native.common, native.pilot
WINDOWS = (1, 2, 4, 8, 16)
ROLES = ('reused', 'invalidated', 'superseded', 'cancelled')
VALIDATORS = ('prefix', 'owner_scope', 'counter')
SAME_OWNER = ('parallel', 'chain', 'commit')
COORDINATORS = ('base', 'pipeline', 'deltacache', 'deltacache_no_norm_cache')
DELTACACHE_FAMILY = ('deltacache', 'deltacache_no_norm_cache')


@dataclass
class Build:
    """One dispatched build of one request; a request may be rebuilt."""
    index: int
    planned: object
    key: tuple
    dispatched_ns: int
    superseded: bool = False
    role: str | None = None
    result: bytes | None = None
    row: dict | None = None


@dataclass
class Slot:
    index: int
    request: object
    owner: int
    admitted_ns: int
    planned: object = None
    view: object = None
    key: tuple = ()
    live: Build | None = None
    received_ns: int | None = None
    builds: int = 0


def planning_key(backend, view, planned, validator: str) -> tuple:
    """What the active validator binds, from plan-time fields (scheduling only).

    Commit-time validation remains authoritative; a wrong prediction costs a
    rebuild or a fallback, never an unchecked commit.
    """
    owner = backend.owner_shard(view, planned.target_node)
    if validator == 'counter':
        return owner, view.shard_versions[owner]
    histories, _ = normalized_shard_history(view)
    key = (owner, view.shard_versions[owner], histories[owner])
    return key + (planned.step, tuple(view.deleted_nodes)) if validator == 'prefix' else key


def execute(backend, parent, requests, queries, arm: str, pool, *, window: int = 4,
            method: str = 'no_new', validator: str = 'prefix', aborted=frozenset(),
            repair: bool = True, same_owner: str = 'parallel', coordinator: str = 'base',
            arrival_offsets_ns=None, reference=None,
            stream_output_hashes: bool = False, decomposition: bool = False,
            clock_ns=time.perf_counter_ns, sleep=time.sleep) -> dict:
    aborted = frozenset(aborted)
    if (arm not in ('legacy_parallel', 'method') or method not in ('full', 'no_new')
            or isinstance(window, bool) or window not in WINDOWS or not requests
            or [r.step for r in requests] != list(range(len(requests)))
            or len({r.target_node for r in requests}) != len(requests)
            or not aborted <= set(range(len(requests))) or len(aborted) == len(requests)
            or validator not in VALIDATORS or same_owner not in SAME_OWNER or coordinator not in COORDINATORS
            or (arm == 'legacy_parallel' and coordinator != 'base')
            or (arm == 'legacy_parallel' and same_owner != 'parallel')
            or (arm == 'legacy_parallel' and validator != 'prefix')
            or getattr(pool, 'busy', None) or pool.pending or pool.cache):
        raise ValueError('Invalid pipelined execution configuration or busy pool')
    is_method = arm == 'method'
    # decomposition=True (paper five-arm rerun only): the method without per-owner prediction reuse.
    if backend.config.reuse_owner_predictions != is_method and not (decomposition and is_method):
        raise ValueError('Baseline prediction reuse must remain disabled')
    arrivals = None if arrival_offsets_ns is None else visible.ArrivalGate(tuple(arrival_offsets_ns))
    if arrivals is not None and len(arrivals.offsets_ns) != len(requests):
        raise ValueError('Arrival and request counts differ')
    if not is_method:
        service = pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
    else:
        kind = CounterColdPrefix if validator == 'counter' else withdrawal.WithdrawalColdPrefix
        if coordinator == 'pipeline':
            kind = coordinator_base.base_service_class(kind)
        elif coordinator in DELTACACHE_FAMILY:
            kind = deltacache_coordinator.deltacache_service_class(kind)
        options = {} if validator == 'counter' else dict(validator=validator)
        service = kind(backend, auto_publish_query_cache=False,
                       reuse_commit_view=method == 'full' or coordinator in DELTACACHE_FAMILY, **options)
    pool.reset_run()
    phases, prefixes, outputs, hashes, timeline, builds = [], [], [], [], [], []
    counts = dict(constructed=0, realized_reuse=0, invalidated_candidates=0,
                  superseded_candidates=0, cancelled_candidates=0)
    slots: dict[int, Slot] = {}
    folds = committed = head = admit = max_visible = 0

    def measure(step, phase, function):
        phase_start = clock_ns() - started
        result, elapsed = common.timed(backend, function)
        phases.append(dict(step=step, phase=phase, duration_ns=elapsed, start_ns=phase_start))
        return result

    def owner_of(request):
        return backend.owner_shard(parent, request.target_node)

    def project(chunk):
        """Plan method slots in order on the running projection (models unused)."""
        nonlocal projection
        for offset in range(0, len(chunk), 4):
            part = chunk[offset:offset + 4]
            planned = tuple(replace(s.request, step=projection.step + i) for i, s in enumerate(part))
            if coordinator in ('pipeline', *DELTACACHE_FAMILY):
                views, tail = coordinator_base.project_views(service, projection, planned)
            else:
                views = cp.prepare_cold_prefix_views(backend, projection, planned)
                last, request = views[-1], planned[-1]
                owner = backend.owner_shard(last, request.target_node)
                tail = service._logical_successor(last, request, owner, last.shard_models[owner])
            for slot, plan, view in zip(part, planned, views):
                slot.planned, slot.view = plan, view
                slot.key = planning_key(backend, view, plan, validator)
            projection = tail

    def dispatch():
        idle = pool.idle
        if not idle:
            return
        queued = [slots[i] for i in range(head, admit) if slots[i].live is None]
        if is_method:
            if same_owner != 'parallel':
                queued = [s for s in queued if all(
                    slots[i].owner != s.owner or (same_owner == 'chain' and slots[i].live is not None
                                                  and slots[i].live.result is not None)
                    for i in range(head, s.index))]
            for connection, slot in zip(idle, queued):
                build = Build(slot.index, slot.planned, slot.key, clock_ns() - started)
                pack = (deltacache_coordinator.deltacache_pack_cold_view if coordinator in DELTACACHE_FAMILY else
                        coordinator_base.fast_pack_cold_view if coordinator == 'pipeline' else native.pack_cold_view)
                mode = {'deltacache': 'deltacache_compact', 'deltacache_no_norm_cache': 'deltacache_compact_no_norm_cache'}.get(coordinator, 'native_compact')
                payload = (context, pack(pool.transport_backend, slot.view), mode, [slot.planned])
                pool.submit(connection, payload, [build])
                slot.live, slot.builds = build, slot.builds + 1
                builds.append(build)
            return
        busy_owners = {slots[i].owner for i in range(head, admit) if slots[i].live is not None}
        snapshot = None
        for connection in idle:
            chain = []
            for slot in queued:
                if slot.live is None and slot.owner not in busy_owners and (not chain or slot.owner == chain[0].owner):
                    chain.append(slot)
            if not chain:
                return
            if snapshot is None:
                snapshot = pilot._cpu_transfer_snapshot(None, state)
            now = clock_ns() - started
            chain_builds = [Build(s.index, s.request, (s.owner,), now) for s in chain]
            pool.submit(connection, (*snapshot, 'parallel', [s.request for s in chain]), chain_builds)
            for slot, build in zip(chain, chain_builds):
                slot.live, slot.builds = build, slot.builds + 1
            builds.extend(chain_builds)
            busy_owners.add(chain[0].owner)

    def receive(events):
        now = clock_ns() - started
        for build, payload, row in events:
            build.result, build.row = payload, row
            slot = slots.get(build.index)
            if slot is not None and slot.live is build:
                slot.received_ns = now

    def reveal_withdrawal(slot):
        """Head is withdrawn: cancel its build, replan later slots, rebuild stale work."""
        nonlocal projection
        if slot.live is not None:
            slot.live.role = 'cancelled'
            counts['cancelled_candidates'] += 1
        later = [slots[i] for i in range(slot.index + 1, admit)]
        if is_method:
            projection = service.logical_state_view(state)
            old = {s.index: s.key for s in later}
            project(later)
            stale = [s for s in later if s.live is not None and s.key != old[s.index]]
        else:
            stale = [s for s in later if s.live is not None and s.owner == slot.owner]
        if repair:
            for other in stale:
                other.live.superseded, other.live.role = True, 'superseded'
                counts['superseded_candidates'] += 1
                other.live, other.received_ns = None, None

    common.sync(backend)
    started = clock_ns()
    backend.reset_prediction_cache()
    pool.transport_backend._cold_tensor_digests = None
    if coordinator == 'pipeline':
        coordinator_base.install(backend, pool.transport_backend)
    elif coordinator in DELTACACHE_FAMILY:
        deltacache_coordinator.install(backend, pool.transport_backend)
    state = measure(-1, 'state_init', lambda: service.initial_state(parent,
        dataset_sha256=parent.data._e1_dataset_sha256) if is_method else backend.clone_state(parent))
    if is_method:
        measure(-1, 'prediction_cache_init', lambda: backend.ensemble_output(service.logical_state_view(state)))
        context = native.ColdPrefixContext.from_state(state)
        projection = service.logical_state_view(state)
        base = projection.step
    else:
        projection, base = None, state.step
    while head < len(requests):
        # A finished worker stays busy until its result is read; collect
        # without blocking so it can be refilled while the head commits.
        if pool.busy:
            receive(measure(head, 'collect_results', lambda: pool.poll(0)))
        elapsed = clock_ns() - started
        fresh_slots = []
        while (admit < len(requests) and admit - head < window
               and (arrivals is None or arrivals.offsets_ns[admit] <= elapsed)):
            request = requests[admit]
            slots[admit] = Slot(admit, request, owner_of(request), elapsed)
            fresh_slots.append(slots[admit])
            admit += 1
        max_visible = max(max_visible, admit - head)
        if fresh_slots and is_method:
            measure(fresh_slots[0].index, 'prefix_planning', lambda: project(fresh_slots))
        if pool.idle and any(slots[i].live is None for i in range(head, admit)):
            before = len(builds)
            measure(head, 'transfer_dispatch', dispatch)
            counts['constructed'] += len(builds) - before
        slot = slots.get(head)
        if slot is not None and head in aborted:
            measure(head, 'withdrawal_replan', lambda: reveal_withdrawal(slot))
            timeline.append(dict(step=head, withdrawn=True, admitted_ns=slot.admitted_ns,
                                 arrival_ns=None if arrivals is None else arrivals.offsets_ns[head]))
            del slots[head]
            head += 1
            continue
        if slot is not None and slot.live is not None and slot.live.result is not None:
            build = slot.live
            actual = replace(slot.request, step=base + committed)
            result = native.pickle.loads(build.result)
            if is_method:
                check, transition = measure(head, 'validate_route_commit',
                    lambda: service.route_prefix_candidate(state, actual, result))
                valid = check.verdict is cp.DependencyVerdict.VALID
                if not valid:
                    phases[-1]['phase'] = 'fallback_fresh'
                state, output = transition.next_state, transition.output
            else:
                valid = withdrawal._baseline_binding(backend, state, actual, result)
                if valid:
                    state = measure(head, 'commit', lambda: pilot.advance_owner(service, state, actual, result))
                else:
                    state = measure(head, 'fallback_fresh', lambda: backend.fresh_unlearn(state, actual).next_state)
                output = measure(head, 'ensemble', lambda: backend.ensemble_output(state))
            build.role = 'reused' if valid else 'invalidated'
            counts['realized_reuse' if valid else 'invalidated_candidates'] += 1
            commit_ns = clock_ns() - started
            groups = measure(head, 'materialize_serve', lambda: tuple(
                native.np.ascontiguousarray(output.probabilities[native.np.asarray(nodes, dtype=native.np.int64)]).copy()
                for nodes in queries[head]))
            served_ns = clock_ns() - started
            if stream_output_hashes or reference is not None:
                observed = measure(head, 'output_hash', lambda: dict(
                    output=pilot.probability_output_sha256(output.probabilities),
                    queries=[pilot.probability_output_sha256(q) for q in groups]))
                hashes.append(observed)
            else:
                outputs.append((output.probabilities, groups))
            if reference is not None:
                current = service.logical_state_view(state) if is_method else state
                full = dict(state=pilot.backend_state_fingerprint(current), **observed)
                if full != reference[committed]:
                    raise RuntimeError(f'Pipelined prefix mismatch {arm}/{validator} step{head}')
                prefixes.append(dict(step=actual.step, observed=full, match=True))
            arrival = None if arrivals is None else arrivals.offsets_ns[head]
            timeline.append(dict(step=head, withdrawn=False, committed_step=actual.step,
                admitted_ns=slot.admitted_ns, dispatched_ns=build.dispatched_ns,
                candidate_received_ns=slot.received_ns, commit_output_ready_ns=commit_ns,
                query_complete_ns=served_ns, arrival_ns=arrival, builds=slot.builds, reused=valid,
                queue_wait_ns=None if arrival is None else slot.admitted_ns - arrival,
                commit_latency_ns=None if arrival is None else commit_ns - arrival,
                query_latency_ns=None if arrival is None else served_ns - arrival,
                arrived_uncommitted_after_query=(None if arrivals is None else
                    arrivals.arrived(served_ns) - head - 1)))
            committed += 1
            del slots[head]
            head += 1
            if is_method and len(state.overlays) == 4:
                state = measure(actual.step, 'fold', lambda: service.fold(state))
                folds += 1
            continue
        # Nothing committable: wait for a worker result, or for the next arrival.
        timeout = None
        if arrivals is not None and admit < len(requests) and admit - head < window:
            timeout = max(0, arrivals.offsets_ns[admit] - (clock_ns() - started)) / 1e9
        if pool.busy:
            receive(measure(head, 'worker_wait', lambda: pool.poll(timeout)))
        elif timeout is not None:
            wait_started = clock_ns()
            sleep(timeout)
            phases.append(dict(step=head, phase='idle_for_arrival', duration_ns=clock_ns() - wait_started))
        else:
            raise RuntimeError('Pipelined driver stalled without work or arrivals')
    common.sync(backend)
    elapsed = clock_ns() - started
    # Discarded builds may still run; drain them outside the measured loop.
    drain_started = clock_ns()
    receive(pool.drain())
    drain_ns = clock_ns() - drain_started
    if any(b.role is None for b in builds) or any(b.row is None for b in builds):
        raise RuntimeError('A dispatched build was never resolved')
    if not stream_output_hashes and reference is None:
        hashes = [dict(output=pilot.probability_output_sha256(p),
                       queries=[pilot.probability_output_sha256(q) for q in groups]) for p, groups in outputs]
    current = service.logical_state_view(state) if is_method else state
    worker = lambda names: sum(b.row['compute_ns'] for b in builds if b.role in names) / 1e9
    prediction = getattr(backend, '_owner_prediction_cache', None)
    digests = getattr(pool.transport_backend, '_cold_tensor_digests', None)
    return dict(elapsed_ns=elapsed, drain_ns=drain_ns, driver='pipelined-sliding/v1', arm=arm,
        method=method, validator=validator, repair=repair, same_owner=same_owner, coordinator=coordinator, window=window, folds=folds,
        submitted=len(requests), withdrawn=sorted(aborted), committed=committed,
        max_visible=max_visible, **counts, validated_candidates=committed if is_method else 0,
        unused_candidates=0, worker_rows=len(builds),
        role_counts={role: sum(b.role == role for b in builds) for role in ROLES},
        total_worker_seconds=worker(ROLES), wasted_worker_seconds=worker(ROLES[1:]),
        coordinator_fallback_seconds=sum(p['duration_ns'] for p in phases if p['phase'] == 'fallback_fresh') / 1e9,
        prediction_cache_bytes=getattr(prediction, 'payload_bytes', 0),
        digest_snapshot_bytes=getattr(digests, 'snapshot_bytes', 0),
        final_live_overlays=len(state.overlays) if is_method else 0,
        phases=phases, prefixes=prefixes, timeline=timeline,
        worker_roles=[dict(step=b.index, role=b.role, compute_ns=b.row['compute_ns']) for b in builds],
        final_state=pilot.backend_state_fingerprint(current), output_hashes=hashes,
        stream_output_hashes=stream_output_hashes,
        timing_scope='Sliding admission; loop ends at the last commit; discarded builds drained outside the loop',
        route_scope='Commit-time validation authoritative; planning keys only schedule rebuilds')
