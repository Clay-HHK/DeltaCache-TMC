"""Merged-deletion unlearning: queued deletions are unlearned together.

When the previous batch has committed, the driver takes every arrived, uncommitted request
(at most `window`, or all of them with window=None) as one batch. Each owner touched by the
batch is retrained once, on the data with every batch deletion up to that owner's last request
applied, with the baseline's training code on the same worker pool; owners run in parallel on
the workers. The batch then commits in order with those models, and every query of the batch
is served on the batch-end state. Retraining is from scratch with a per-owner seed, so the
batch-end state equals the sequential fresh state at that prefix (checked per batch end);
intermediate prefix states are never materialized, so the queries of earlier steps in a batch
are answered on a later state. The next batch is formed after the current one commits (no
pipelining across batches). Withdrawals are not modelled.
"""
from __future__ import annotations

import time
from dataclasses import replace

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import visible_window_driver as visible

common, pilot = native.common, native.pilot
WINDOWS = (2, 4, 8, 16, None)


def execute(backend, parent, requests, queries, pool, *, window=None, arrival_offsets_ns=None, reference=None,
            clock_ns=time.perf_counter_ns, sleep=time.sleep) -> dict:
    if (backend.config.reuse_owner_predictions or window not in WINDOWS or not requests
            or [r.step for r in requests] != list(range(len(requests)))
            or len({r.target_node for r in requests}) != len(requests)
            or getattr(pool, 'busy', None) or pool.pending or pool.cache):
        raise ValueError('Invalid batch unlearning configuration or busy pool')
    arrivals = None if arrival_offsets_ns is None else visible.ArrivalGate(tuple(arrival_offsets_ns))
    if arrivals is not None and len(arrivals.offsets_ns) != len(requests):
        raise ValueError('Arrival and request counts differ')
    service = pilot.GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
    pool.reset_run()
    phases, timeline, hashes, prefixes, batches, worker_rows = [], [], [], [], [], []

    def measure(step, phase, function):
        phase_start = clock_ns() - started
        result, elapsed = common.timed(backend, function)
        phases.append(dict(step=step, phase=phase, duration_ns=elapsed, start_ns=phase_start))
        return result

    def plan(state, batch):
        """One (owner, view, request) per owner: the view holds every earlier batch deletion."""
        last, view, tasks = {}, state, {}
        for offset, request in enumerate(batch):
            last[backend.owner_shard(state, request.target_node)] = offset
        for offset, request in enumerate(batch):
            actual = replace(request, step=view.step)
            owner = backend.owner_shard(view, request.target_node)
            if last[owner] == offset:
                tasks[owner] = (view, actual)
            # Cold retraining never reads old models, so the view carries the data change only.
            view = service._logical_successor(view, actual, owner, view.shard_models[owner])
        return [(owner, *tasks[owner]) for owner in sorted(last, key=last.get)]

    def retrain(tasks):
        pending, models = list(tasks), {}
        while pending or pool.busy:
            for connection in pool.idle:
                if not pending:
                    break
                owner, view, actual = pending.pop(0)
                pool.submit(connection, (*pilot._cpu_transfer_snapshot(None, view), 'parallel', [actual]), [owner])
            for owner, payload, row in pool.poll(None):
                result = native.pickle.loads(payload)
                if result['owner'] != owner:
                    raise RuntimeError('Batch retrain returned another owner')
                models[owner] = result['model']
                worker_rows.append(row)
        return models

    def commit(state, batch, models):
        for request in batch:
            actual = replace(request, step=state.step)
            owner = backend.owner_shard(state, request.target_node)
            state = service._logical_successor(state, actual, owner, models[owner])
        return state, backend.ensemble_output(state)

    common.sync(backend)
    started = clock_ns()
    backend.reset_prediction_cache()
    state = measure(-1, 'state_init', lambda: backend.clone_state(parent))
    head = 0
    while head < len(requests):
        elapsed = clock_ns() - started
        if arrivals is not None and arrivals.offsets_ns[head] > elapsed:
            wait_started = clock_ns()
            sleep((arrivals.offsets_ns[head] - elapsed) / 1e9)
            phases.append(dict(step=head, phase='idle_for_arrival', duration_ns=clock_ns() - wait_started))
            continue
        end = head + 1
        while (end < len(requests) and (window is None or end - head < window)
               and (arrivals is None or arrivals.offsets_ns[end] <= elapsed)):
            end += 1
        batch = requests[head:end]
        tasks = measure(head, 'batch_planning', lambda: plan(state, batch))
        models = measure(head, 'worker_wait', lambda: retrain(tasks))
        state, output = measure(head, 'commit_ensemble', lambda: commit(state, batch, models))
        commit_ns = clock_ns() - started
        output_hash = measure(head, 'output_hash', lambda: pilot.probability_output_sha256(output.probabilities))
        for offset, request in enumerate(batch):
            step = head + offset
            groups = tuple(native.np.ascontiguousarray(output.probabilities[native.np.asarray(nodes, dtype=native.np.int64)]).copy()
                           for nodes in queries[step])
            served_ns = clock_ns() - started
            observed = dict(output=output_hash, queries=[pilot.probability_output_sha256(q) for q in groups])
            hashes.append(observed)
            arrival = None if arrivals is None else arrivals.offsets_ns[step]
            timeline.append(dict(step=step, withdrawn=False, committed_step=step, batch=len(batches),
                prefix_exact=step == end - 1, admitted_ns=elapsed, commit_output_ready_ns=commit_ns,
                query_complete_ns=served_ns, arrival_ns=arrival,
                queue_wait_ns=None if arrival is None else elapsed - arrival,
                commit_latency_ns=None if arrival is None else commit_ns - arrival,
                query_latency_ns=None if arrival is None else served_ns - arrival,
                arrived_uncommitted_after_query=None if arrivals is None else arrivals.arrived(served_ns) - step - 1))
        if reference is not None:
            full = dict(state=pilot.backend_state_fingerprint(state), **hashes[-1])
            if full != reference[end - 1]:
                raise RuntimeError(f'Batch-end state differs from fresh at step {end - 1}')
            prefixes.append(dict(step=end - 1, observed=full, match=True))
        batches.append(dict(start=head, end=end, size=end - head, owners=len(tasks)))
        head = end
    common.sync(backend)
    elapsed = clock_ns() - started
    sizes = [b['size'] for b in batches]
    return dict(elapsed_ns=elapsed, drain_ns=0, driver='batch-unlearning/v1', arm='merged_deletion',
        window=window, submitted=len(requests), withdrawn=[], committed=len(requests),
        batches=len(batches), mean_batch_size=sum(sizes) / len(sizes), max_batch_size=max(sizes),
        constructed=len(worker_rows), retrains=len(worker_rows), invalidated_candidates=0,
        skipped_intermediate_states=len(requests) - len(batches), prefix_exact_steps=len(batches),
        batch_end_steps=[b['end'] - 1 for b in batches], batch_records=batches,
        total_worker_seconds=sum(r['compute_ns'] for r in worker_rows) / 1e9, wasted_worker_seconds=0.0,
        phases=phases, prefixes=prefixes, timeline=timeline, output_hashes=hashes,
        final_state=pilot.backend_state_fingerprint(state), stream_output_hashes=True,
        timing_scope='Batch formed after the previous batch commits; loop ends at the last batch commit',
        route_scope='Batch-end states equal sequential fresh; intermediate prefix states are not materialized')
