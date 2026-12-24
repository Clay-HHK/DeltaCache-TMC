#!/usr/bin/env python3
"""Online service episodes (Fig. "Online", Tables "Withdrawal" and "Merged-deletion").

All arms face the same absolute arrival times, at a rate relative to the
calibrated parallel reference throughput. Arms are DeltaCache and parallel
reference execution at W=2/4/8, the distinct-owner batch scheduler at W=4, and
merged-deletion unlearning (at most four queued requests per batch, or all
arrived requests), which is checked at every batch end and does not model
withdrawals. An optional outcome-independent withdrawal rate is revealed at the
commit head. Every other arm is audited per prefix, and each timed episode is
checked on all outputs and the final state. Episodes are the statistical unit.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from deltacache.execution import withdrawal
from deltacache.execution import merged_deletion
from deltacache.execution import sliding_window_driver
from experiments import load_calibration
from deltacache.execution import visible_window_driver
from deltacache.execution.shared_pool import SharedPool, idle_gpus
from deltacache.workloads.online_traces import arrivals, queries, targets, trace_seeds
from experiments.end_to_end import check_config, load_method_config

native = visible_window_driver.native
common, pilot = native.common, native.pilot
MODEL_SEED = 41169
ARMS = {
    'parallel_reference_w2': ('pipe', 'legacy_parallel', 2), 'parallel_reference_w4': ('pipe', 'legacy_parallel', 4),
    'parallel_reference_w8': ('pipe', 'legacy_parallel', 8), 'deltacache_pipeline_w2': ('pipe', 'method', 2),
    'deltacache_pipeline_w4': ('pipe', 'method', 4), 'deltacache_pipeline_w8': ('pipe', 'method', 8),
    'distinct_owner_batch_w4': ('batch', 'legacy_parallel', 4), 'distinct_owner_speculative_w4': ('batch', 'method', 4),
    'deltacache_w2': ('pipe', 'method', 2), 'deltacache_w4': ('pipe', 'method', 4), 'deltacache_w8': ('pipe', 'method', 8),
    'merged_deletion_w4': ('coalesce', 'legacy_parallel', 4), 'merged_deletion_all': ('coalesce', 'legacy_parallel', None),
}
LOCKED = ('deltacache_pipeline', 'deltacache')


def run_arm(name, config, original, optimized, parent, requests, query_steps, pool, *, aborted=frozenset(),
            offsets=None, reference=None, stream=True, clock_ns=time.perf_counter_ns, sleep=time.sleep):
    driver, arm, window = ARMS[name]
    backend = original if arm == 'legacy_parallel' else optimized
    timing = dict(arrival_offsets_ns=offsets, reference=reference, clock_ns=clock_ns, sleep=sleep)
    if driver == 'coalesce':
        if aborted:
            raise ValueError('Batch unlearning arms do not model withdrawals')
        return merged_deletion.execute(original, parent, requests, query_steps, pool, window=window, **timing)
    if driver == 'pipe':
        extra = {} if arm == 'legacy_parallel' else dict(method=config['method'], validator=config['validator'],
            repair=config['repair'], same_owner=config['same_owner'], coordinator=config['coordinator'])
        return sliding_window_driver.execute(backend, parent, requests, query_steps, arm, pool, window=window,
            aborted=aborted, stream_output_hashes=stream, **extra, **timing)
    if aborted:
        return withdrawal.execute(backend, parent, requests, query_steps, arm, pool, aborted=aborted,
            window=window, method='no_new', validator='prefix', **timing)
    return visible_window_driver.execute(backend, parent, requests, query_steps, arm, pool, window=window,
        method='no_new', stream_output_hashes=stream, **timing)


def latency_summary(result) -> dict:
    """Percentiles over committed requests only; withdrawn requests are excluded."""
    rows = [r for r in result['timeline'] if not r.get('withdrawn') and r.get('arrival_ns') is not None]
    summary = dict(committed=len(rows), loop_seconds=result['elapsed_ns'] / 1e9,
                   throughput_requests_per_second=len(rows) / (result['elapsed_ns'] / 1e9))
    for key in ('queue_wait_ns', 'commit_latency_ns', 'query_latency_ns'):
        values = [r[key] for r in rows if r.get(key) is not None]
        for percentile in (50, 95, 99):
            summary[f'{key[:-3]}_p{percentile}_seconds'] = (
                float(np.percentile(values, percentile)) / 1e9 if values else None)
    backlog = [r['arrived_uncommitted_after_query'] for r in rows if r.get('arrived_uncommitted_after_query') is not None]
    summary['max_arrived_uncommitted'] = max(backlog) if backlog else None
    if rows:
        last = max(rows, key=lambda r: r['arrival_ns'])
        summary['drain_after_last_arrival_seconds'] = (last['query_complete_ns'] - last['arrival_ns']) / 1e9
    return summary


def run_episode(case, *, arms, config, original, optimized, parent, requests, query_steps, offsets, aborted,
                pool, order_seed, row_fields, clock_ns=time.perf_counter_ns, sleep=time.sleep) -> list:
    committed, committed_queries = withdrawal.committed_stream(requests, query_steps, aborted)
    gold = load_calibration.fresh_oracle(original, parent, committed, committed_queries)
    common.dump(case / 'oracle.json', dict(final_state=gold['final_state'], output_hashes=gold['output_hashes'],
        withdrawn=sorted(aborted), elapsed_ns=gold['elapsed_ns']))
    reference = [r['observed'] for r in gold['prefixes']]
    for name in arms:
        audit = run_arm(name, config, original, optimized, parent, requests, query_steps, pool,
                        aborted=aborted, reference=reference)
        checked = audit['batch_end_steps'] if ARMS[name][0] == 'coalesce' else committed
        if audit['final_state'] != gold['final_state'] or len(audit['prefixes']) != len(checked):
            raise RuntimeError(f'Audit differs from committed fresh: {name}')
    rows = []
    shift = order_seed % len(arms)
    for order, name in enumerate(arms[shift:] + arms[:shift]):
        run_arm(name, config, original, optimized, parent, requests[:4], query_steps, pool)
        pool.rows.clear()
        pool.transferred_bytes = 0
        result = run_arm(name, config, original, optimized, parent, requests, query_steps, pool, aborted=aborted,
                         offsets=offsets, clock_ns=clock_ns, sleep=sleep)
        # Batch unlearning serves earlier steps of a batch on the batch-end state: compare batch ends only.
        steps = result['batch_end_steps'] if ARMS[name][0] == 'coalesce' else range(len(gold['output_hashes']))
        if (result['final_state'] != gold['final_state'] or len(result['output_hashes']) != len(gold['output_hashes'])
                or any(result['output_hashes'][j] != gold['output_hashes'][j] for j in steps)):
            raise RuntimeError(f'Timed episode differs from committed fresh: {name}')
        common.dump(case / f'{name}.json', {k: v for k, v in result.items() if k != 'output_hashes'})
        common.write_csv(case / f'{name}_workers.csv', pool.rows or [dict(step=None)])
        driver, arm, window = ARMS[name]
        rows.append(dict(**row_fields, arm=name, driver=driver, window=window or 'all', order=order,
            validator=config['validator'] if arm == 'method' and driver == 'pipe' else 'registered',
            coordinator=config['coordinator'] if arm == 'method' and driver == 'pipe' else 'base',
            withdrawn=len(aborted), **latency_summary(result),
            constructed=result.get('constructed'), invalidated=result.get('invalidated_candidates'),
            superseded=result.get('superseded_candidates', 0), cancelled=result.get('cancelled_candidates', 0),
            wasted_worker_seconds=result.get('wasted_worker_seconds'),
            batches=result.get('batches'), mean_batch_size=result.get('mean_batch_size'),
            retrains=result.get('retrains'), skipped_intermediate_states=result.get('skipped_intermediate_states'),
            prefix_exact_steps=result.get('prefix_exact_steps'),
            worker_synchronized_wall_seconds=sum(r['compute_ns'] for r in pool.rows) / 1e9, mismatches=0))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset', choices=('synthetic_smoke', 'pubmed'), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--workload', choices=('uniform', 'repeated', 'hot90'), required=True)
    parser.add_argument('--arrival-pattern', choices=('poisson', 'burst'), required=True)
    parser.add_argument('--load-ratio', type=float, choices=(.25, .8, 1.1), required=True)
    parser.add_argument('--episode', type=int, required=True)
    parser.add_argument('--deletions', type=int, choices=(16, 256, 512), default=256)
    parser.add_argument('--withdrawal-p', type=float, choices=(0.0, 0.1), default=0.0)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--method-config', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--dev-validator', choices=('prefix', 'owner_scope'), default='owner_scope')
    parser.add_argument('--dev-coordinator', choices=sliding_window_driver.COORDINATORS, default='deltacache')
    args = parser.parse_args()
    smoke = args.dataset == 'synthetic_smoke'
    if args.development == bool(args.method_config) and not smoke:
        parser.error('Choose exactly one of --development and --method-config')
    if args.development and args.episode != 0:
        parser.error('Development runs are restricted to the registered pilot episode 0')
    if not smoke and args.calibration is None:
        parser.error('Online timing requires the common baseline calibration')
    lock = load_method_config(args.method_config) if args.method_config else None
    config = check_config(lock['config'] if lock else dict(validator=args.dev_validator,
        coordinator=args.dev_coordinator, window=4, same_owner='parallel', repair=True, method='no_new'))
    deltacache = config['coordinator'] in sliding_window_driver.DELTACACHE_FAMILY
    locked = lock['method'] if lock else 'deltacache' if deltacache else 'deltacache_pipeline'
    if any(name.split('_w')[0] in LOCKED and name.split('_w')[0] != locked for name in args.arms):
        parser.error(f'Locked method arms must be named {locked}_wN')
    if args.withdrawal_p and any(ARMS[name][0] == 'coalesce' for name in args.arms):
        parser.error('Batch unlearning arms do not model withdrawals')
    args.out.mkdir(parents=True, exist_ok=False)
    status = dict(status='RUNNING', started_at_ns=time.time_ns())
    common.dump(args.out / 'status.json', status)
    try:
        common.dump(args.out / 'BINDING.json', dict(
            gpus_before=None if smoke else idle_gpus(), args={k: str(v) for k, v in vars(args).items()}))
        common.torch.set_num_threads(4)
        loaded = common.load_dataset(args.dataset, args.data_root, split_seed=2024)
        if not smoke and loaded.manifest['dataset_tensor_sha256'] != common.EXPECTED_DATA[args.dataset]:
            raise ValueError('Dataset content differs from the evaluated version')
        settings = common.BackendConfig(dataset=args.dataset, data_root=str(args.data_root),
            stream_id=f'service-{args.dataset}-{MODEL_SEED}', seed=MODEL_SEED, device='cuda:0',
            num_shards=4 if smoke else 20, shard_epochs=2 if smoke else 100, hidden_channels=8 if smoke else 64)
        original = common.PlainGraphEraserAdapter(settings, loaded.data)
        optimized = common.PlainGraphEraserAdapter(replace(settings, reuse_owner_predictions=True), loaded.data)
        parent = original.initial_state()
        calibration = (load_calibration.read_calibration(args.calibration, loaded.manifest['dataset_tensor_sha256'])
                       if args.calibration else None)
        rate = (8.0 if smoke else calibration['reference_requests_per_second']) * args.load_ratio
        seeds = trace_seeds(args.dataset, MODEL_SEED, args.workload, args.episode)
        selected = targets(parent.data.train_mask.numpy(), parent.shard_assignment.numpy(), count=args.deletions,
                           workload=args.workload, stream_seed=seeds['targets'])
        query_steps = queries(parent.data.test_mask.nonzero(as_tuple=True)[0].numpy(), count=args.deletions,
                              query_seed=seeds['queries'])
        offsets = arrivals(count=args.deletions, rate=rate, pattern=args.arrival_pattern, arrival_seed=seeds['arrivals'])
        requests = tuple(pilot.DeletionRequest(f'service:{args.workload}:{args.episode}:{i}:{t}', i, t)
                         for i, t in enumerate(selected))
        label = f'online/{args.dataset}/{MODEL_SEED}/{args.workload}/episode{args.episode}'
        aborted = withdrawal.withdrawn(label, args.deletions, args.withdrawal_p)
        common.dump(args.out / 'config.json', dict(settings={**asdict(settings)}, dataset_manifest=loaded.manifest,
            method_config=config, method_lock=lock, calibration=calibration, rate=rate, seeds=seeds, arms=args.arms,
            withdrawal_label=label, withdrawal_namespace=withdrawal.NAMESPACE, withdrawn=sorted(aborted),
            requests=[asdict(r) for r in requests], arrival_offsets_ns=offsets,
            scope='synthetic smoke' if smoke else 'development' if args.development else f'locked {locked} online evaluation'))
        if deltacache:
            from deltacache.execution import build_worker
            pool = build_worker.DeltaCacheSharedPool(original, [f'cuda:{i}' for i in range(4)], 4)
        else:
            pool = SharedPool(original, [f'cuda:{i}' for i in range(4)], 4)
        try:
            rows = run_episode(args.out, arms=tuple(args.arms), config=config, original=original, optimized=optimized,
                parent=parent, requests=requests, query_steps=query_steps, offsets=offsets, aborted=aborted, pool=pool,
                order_seed=args.episode, row_fields=dict(dataset=args.dataset, workload=args.workload,
                    arrival_pattern=args.arrival_pattern, load_ratio=args.load_ratio, episode=args.episode,
                    deletions=args.deletions, withdrawal_p=args.withdrawal_p, rate=rate))
        finally:
            pool.close()
        common.write_csv(args.out / 'measurements.csv', rows)
        status.update(status='COMPLETE', rows=len(rows), finished_at_ns=time.time_ns())
    except BaseException as error:
        status.update(status='FAILED', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        common.dump(args.out / 'status.json', status)


if __name__ == '__main__':
    main()
