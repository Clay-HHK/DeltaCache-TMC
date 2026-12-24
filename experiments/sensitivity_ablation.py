#!/usr/bin/env python3
"""Sensitivity to W, P and K, the ablations, and ogbn-arxiv.

One invocation covers one graph, one model seed and one partition count K
(--shards). Arms, with window W and P workers:
  base_wW_pP                       parallel reference execution
  deltacache_wW_pP                 the full method
  deltacache_no_norm_cache_wW_pP   without cached normalization
  deltacache_no_speculation_wW_pP  without same-owner speculation
  deltacache_pipeline_wW_pP        without bookkeeping and cached normalization
Every timed run records per-build worker time, peak device memory and resident
memory. --profile makes the job a resource diagnostic, not a timing result.
Every arm is audited per prefix against reference execution once per workload;
every timed run is checked on all outputs and the final state.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_driver
from deltacache.backends.variants import ParameterizedPlainGraphEraserAdapter
from deltacache.execution.profiled_pool import rss_bytes
from experiments.load_calibration import fresh_oracle
from deltacache.workloads.online_traces import DEVELOPMENT_SEEDS, queries, targets, trace_seeds

common, pilot = native.common, native.pilot
# kind: (base arm, validator, same_owner, coordinator)
KINDS = {
    'base': ('legacy_parallel', 'prefix', 'parallel', 'base'),
    'deltacache': ('method', 'owner_scope', 'parallel', 'deltacache'),
    'deltacache_no_norm_cache': ('method', 'owner_scope', 'parallel', 'deltacache_no_norm_cache'),
    'deltacache_no_speculation': ('method', 'owner_scope', 'chain', 'deltacache'),
    'deltacache_pipeline': ('method', 'owner_scope', 'parallel', 'pipeline'),
}
ARM_PATTERN = re.compile(r'^(base|deltacache|deltacache_no_norm_cache|deltacache_no_speculation|deltacache_pipeline)_w(1|2|4|8)_p(1|2|4)$')
DATASETS = ('synthetic_smoke', 'cora', 'pubmed', 'ogbn_arxiv')
WORKLOADS = ('uniform', 'repeated')
# Model seeds of the five preregistered confirmation units (configs/seeds_end_to_end.json).
PREREGISTERED_SEEDS = (1937077964, 971795675, 1391470037, 1210935200, 1182665058)


def parse_arm(name: str) -> tuple:
    match = ARM_PATTERN.match(name)
    if not match:
        raise ValueError(f'Unknown matrix arm {name!r}')
    return match.group(1), int(match.group(2)), int(match.group(3))


def run_arm(name, original, optimized, parent, requests, query_steps, pools, reference=None):
    kind, window, workers = parse_arm(name)
    arm, validator, same_owner, coordinator = KINDS[kind]
    backend = original if arm == 'legacy_parallel' else optimized
    return sliding_window_driver.execute(backend, parent, requests, query_steps, arm, pools[workers],
        window=window, method='no_new', validator=validator, same_owner=same_owner,
        coordinator=coordinator, reference=reference)


def peak(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return max(values) if values else None


def device_peaks(backend) -> dict:
    cuda = backend.device.type == 'cuda'
    return dict(coordinator_peak_allocated_bytes=common.torch.cuda.max_memory_allocated(backend.device) if cuda else None,
                coordinator_peak_reserved_bytes=common.torch.cuda.max_memory_reserved(backend.device) if cuda else None,
                coordinator_rss_bytes=rss_bytes())


def profiled(case, name, repeat, pool, backend, workers):
    """Context for one profiled diagnostic run: worker/coordinator traces and RSS/device samples."""
    from deltacache.execution.gpu_telemetry import DeviceTrace, ResourceSampler
    stack = ExitStack()
    traces = case / f'{name}_repeat_{repeat}_traces'
    sampler = ResourceSampler([os.getpid()] + [p.pid for p, _ in pool.workers], range(workers)).start()
    stack.callback(lambda: common.dump(case / f'{name}_repeat_{repeat}_resource_samples.json', sampler.stop()))
    pool.start_profile(traces)
    stack.callback(pool.stop_profile)
    coordinator = DeviceTrace(traces / 'coordinator.trace.json', backend.device.type == 'cuda').start()
    stack.callback(coordinator.stop)
    return stack, traces


def run_stream(case, *, arms, original, optimized, parent, requests, query_steps, pools, repeats,
               order_seed, row_fields, profile=False) -> list:
    """Fresh oracle, one per-prefix audit per arm, then rotated timed (or profiled) repeats."""
    oracle = fresh_oracle(original, parent, requests, query_steps)
    common.dump(case / 'oracle.json', oracle)
    reference = [p['observed'] for p in oracle['prefixes']]
    for name in arms:
        audit = run_arm(name, original, optimized, parent, requests, query_steps, pools, reference)
        if audit['final_state'] != oracle['final_state'] or len(audit['prefixes']) != len(requests):
            raise RuntimeError(f'Audit differs from fresh: {name}')
        common.dump(case / f'{name}_audit.json', dict(final_state=audit['final_state'],
            prefixes=len(audit['prefixes']), match=True))
    rows = []
    for repeat in range(repeats):
        shift = (repeat + order_seed) % len(arms)
        for order, name in enumerate(arms[shift:] + arms[:shift]):
            kind, window, workers = parse_arm(name)
            arm, validator, same_owner, coordinator = KINDS[kind]
            pool = pools[workers]
            backend = original if arm == 'legacy_parallel' else optimized
            trial_started = time.perf_counter_ns()
            warm = run_arm(name, original, optimized, parent, requests[:4], query_steps, pools)
            pool.rows.clear()
            pool.transferred_bytes = 0
            if backend.device.type == 'cuda':
                common.torch.cuda.reset_peak_memory_stats(backend.device)
            stack, traces = profiled(case, name, repeat, pool, backend, workers) if profile else (ExitStack(), None)
            with stack:
                started = time.perf_counter_ns()
                result = run_arm(name, original, optimized, parent, requests, query_steps, pools)
                call_ns = time.perf_counter_ns() - started
            trial_ns = time.perf_counter_ns() - trial_started
            if result['final_state'] != oracle['final_state'] or result['output_hashes'] != oracle['output_hashes']:
                raise RuntimeError(f'Timed output/query/final state mismatch: {name}')
            activity = None
            if profile:
                from deltacache.execution.gpu_telemetry import activity_summary
                try:
                    activity = activity_summary(traces)
                except (ValueError, KeyError, OSError) as error:
                    activity = dict(status='UNAVAILABLE', error=repr(error),
                                    scope='Raw traces retained; no substitution by worker wall')
                common.dump(case / f'{name}_repeat_{repeat}_gpu_activity.json', activity)
            common.dump(case / f'{name}_repeat_{repeat}.json', {k: v for k, v in result.items() if k != 'output_hashes'})
            common.write_csv(case / f'{name}_repeat_{repeat}_workers.csv', pool.rows)
            phase = {}
            for p in result['phases']:
                phase[p['phase']] = phase.get(p['phase'], 0) + p['duration_ns'] / 1e9
            loop = result['elapsed_ns'] / 1e9
            worker = sum(r['compute_ns'] for r in pool.rows) / 1e9
            rows.append(dict(**row_fields, repeat=repeat, order_index=order, arm=name, kind=kind,
                window=window, workers=workers, validator=validator, same_owner=same_owner,
                coordinator=coordinator, profiled=profile, loop_seconds=loop,
                warm_seconds=warm['elapsed_ns'] / 1e9, call_seconds=call_ns / 1e9,
                trial_with_warm_seconds=trial_ns / 1e9, reserved_device_seconds=workers * loop,
                worker_compute_sum_seconds=worker, worker_busy_fraction=worker / (workers * loop),
                total_worker_seconds=result['total_worker_seconds'],
                wasted_worker_seconds=result['wasted_worker_seconds'],
                constructed=result['constructed'], realized_reuse=result['realized_reuse'],
                invalidated_candidates=result['invalidated_candidates'],
                superseded_candidates=result['superseded_candidates'],
                cancelled_candidates=result['cancelled_candidates'], folds=result['folds'],
                max_visible=result['max_visible'],
                coordinator_fallback_seconds=result['coordinator_fallback_seconds'],
                validate_commit_seconds=phase.get('validate_route_commit', 0),
                worker_wait_seconds=phase.get('worker_wait', 0),
                coordinator_seconds=loop - phase.get('worker_wait', 0),
                transferred_bytes=pool.transferred_bytes,
                result_payload_bytes=sum(r['result_bytes'] for r in pool.rows),
                prediction_cache_bytes=result['prediction_cache_bytes'],
                digest_snapshot_bytes=result['digest_snapshot_bytes'],
                worker_peak_allocated_bytes=peak(pool.rows, 'peak_allocated_bytes'),
                worker_peak_reserved_bytes=peak(pool.rows, 'peak_reserved_bytes'),
                worker_peak_rss_bytes=peak(pool.rows, 'rss_after_build_bytes'), **device_peaks(backend),
                gpu_activity_seconds=(sum(d['activity_seconds'] for d in activity['devices'].values())
                                      if activity and 'devices' in activity else None),
                phases=json.dumps(phase, sort_keys=True), mismatches=0))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    # Development seeds, or a preregistered confirmation model seed.
    parser.add_argument('--model-seed', type=int, default=41169)
    parser.add_argument('--shards', type=int, choices=(10, 20, 40), default=20)
    parser.add_argument('--deletions', type=int, choices=(16, 64, 256), default=64)
    parser.add_argument('--repeats', type=int, choices=(1, 3), default=3)
    parser.add_argument('--workloads', nargs='+', choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    smoke = args.dataset == 'synthetic_smoke'
    arms = tuple(args.arms)
    try:
        parsed = [parse_arm(name) for name in arms]
    except ValueError as error:
        parser.error(str(error))
    if len(set(arms)) != len(arms) or len(set(args.workloads)) != len(args.workloads):
        parser.error('Arms and workloads must be unique')
    if args.profile and (args.repeats != 1 or args.deletions != 16):
        parser.error('Profiled diagnostics are one pass over 16 deletions')
    if args.model_seed not in DEVELOPMENT_SEEDS + PREREGISTERED_SEEDS:
        parser.error('Model seed must be a development or preregistered confirmation seed')
    if smoke and (args.deletions != 16 or args.repeats != 1):
        parser.error('Smoke uses 16 deletions and one repeat')
    args.out.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', active_workload=None, completed_workloads=[], started_at_ns=time.time_ns())
    common.dump(args.out / 'status.json', state)
    suite_started = time.perf_counter_ns()
    try:
        common.torch.set_num_threads(4)
        loaded = common.load_dataset(args.dataset, args.data_root, split_seed=2024)
        expected = common.EXPECTED_DATA.get(args.dataset)
        if expected and loaded.manifest['dataset_tensor_sha256'] != expected:
            raise ValueError('Dataset content differs from the evaluated version')
        settings = common.BackendConfig(dataset=args.dataset, data_root=str(args.data_root),
            stream_id=f'matrix-{args.dataset}-{args.model_seed}-s{args.shards}', seed=args.model_seed,
            device='cuda:0', num_shards=args.shards, shard_epochs=2 if smoke else 100,
            hidden_channels=8 if smoke else 64)
        original = ParameterizedPlainGraphEraserAdapter(settings, loaded.data)
        optimized = ParameterizedPlainGraphEraserAdapter(replace(settings, reuse_owner_predictions=True), loaded.data)
        parent, parent_ns = common.timed(original, original.initial_state)
        common.dump(args.out / 'config.json', dict(settings=asdict(settings), dataset_manifest=loaded.manifest,
            arms=arms, kinds={k: KINDS[k] for k in sorted({p[0] for p in parsed})}, model_seed=args.model_seed,
            shards=args.shards, deletions=args.deletions, repeats=args.repeats, workloads=args.workloads,
            episode=0, profile=args.profile, parent_ns=parent_ns,
            torch=common.torch.__version__, pyg=common.torch_geometric.__version__,
            scope=('synthetic interface smoke' if smoke else 'resource diagnostic (profiled, not timing)'
                   if args.profile else 'offline matrix')))
        from deltacache.execution import build_worker
        started = time.perf_counter_ns()
        pools = {}
        rows = []
        try:
            for workers in sorted({p[2] for p in parsed}):
                pools[workers] = build_worker.DeltaCacheSharedPool(original, [f'cuda:{i}' for i in range(workers)], 4)
            setup_ns = time.perf_counter_ns() - started
            train = parent.data.train_mask.numpy()
            owners = parent.shard_assignment.numpy()
            test_nodes = parent.data.test_mask.nonzero(as_tuple=True)[0].numpy()
            for index, workload in enumerate(args.workloads):
                state['active_workload'] = workload
                common.dump(args.out / 'status.json', state)
                seeds = trace_seeds(args.dataset, args.model_seed, workload, 0)
                selected = targets(train, owners, count=args.deletions, workload=workload, stream_seed=seeds['targets'])
                query_steps = queries(test_nodes, count=args.deletions, query_seed=seeds['queries'])
                requests = tuple(pilot.DeletionRequest(f'matrix:{args.dataset}:s{args.shards}:{workload}:{i}:{target}',
                                                       i, target) for i, target in enumerate(selected))
                case = args.out / f'stream_{index}'
                case.mkdir()
                common.dump(case / 'schedule.json', dict(workload=workload, seeds=seeds,
                    requests=[asdict(r) for r in requests], queries=query_steps))
                print('STREAM', args.dataset, args.model_seed, args.shards, workload, flush=True)
                rows.extend(run_stream(case, arms=arms, original=original, optimized=optimized, parent=parent,
                    requests=requests, query_steps=query_steps, pools=pools, repeats=args.repeats,
                    order_seed=index + DATASETS.index(args.dataset) + (DEVELOPMENT_SEEDS + PREREGISTERED_SEEDS).index(args.model_seed)
                    + (10, 20, 40).index(args.shards), profile=args.profile,
                    row_fields=dict(dataset=args.dataset, model_seed=args.model_seed, shards=args.shards,
                                    deletions=args.deletions, workload=workload)))
                common.write_csv(args.out / 'measurements.csv', rows)
                state['completed_workloads'].append(workload)
                common.dump(args.out / 'status.json', state)
        finally:
            started = time.perf_counter_ns()
            for pool in pools.values():
                pool.close()
            teardown_ns = time.perf_counter_ns() - started
        state.update(status='COMPLETE', active_workload=None, rows=len(rows), parent_ns=parent_ns,
            pool_setup_ns=setup_ns, pool_teardown_ns=teardown_ns, suite_wall_ns=time.perf_counter_ns() - suite_started)
    except BaseException as error:
        state.update(status='FAILED', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        common.dump(args.out / 'status.json', state)


if __name__ == '__main__':
    main()
