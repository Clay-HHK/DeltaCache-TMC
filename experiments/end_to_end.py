#!/usr/bin/env python3
"""End-to-end time on fixed streams (Fig. "End-to-End Time", Table "Resources").

One invocation covers one dataset and one preregistered seed unit over the four
fixed streams. Arms:
  deltacache                     the full method, W=4
  parallel_reference_w4          parallel reference execution, W=4
  distinct_owner_batch_w4        distinct-owner batch scheduler, W=4
  deltacache_no_speculation_w4   DeltaCache without same-owner speculation
  deltacache_pipeline            DeltaCache without incremental bookkeeping and cached normalization
  distinct_owner_speculative_w4  fixed-window speculative driver (not in the paper)
Every arm is audited per prefix against sequential reference execution; every
timed run is checked on all outputs and the final state. synthetic_smoke runs a
small generated graph and needs no seed registry.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import distinct_owner_batch as registered
from deltacache.execution import sliding_window_driver
from deltacache.workloads.seed_registry import WORKLOADS, load_registry
from deltacache.execution.sliding_window_pool import PipelinePool
from deltacache.execution.launch_ready_pool import LaunchReadyPool

common, pilot = native.common, native.pilot
ARMS = ('parallel_reference_w4', 'deltacache_pipeline', 'deltacache_no_speculation_w4', 'distinct_owner_batch_w4', 'distinct_owner_speculative_w4')
PAPER_ARMS = ('deltacache', 'parallel_reference_w4', 'distinct_owner_batch_w4')
# The locked pipelined method is reported under its lock's method name ('deltacache_pipeline' or 'deltacache').
LOCKED_ARMS = ('deltacache_pipeline', 'deltacache')
ARM_CHOICES = ARMS + ('deltacache',)
CONFIG_KEYS = {'validator': ('prefix', 'owner_scope'), 'coordinator': sliding_window_driver.COORDINATORS,
               'window': (4,), 'same_owner': ('parallel',), 'repair': (True,), 'method': ('no_new',)}


class ConfirmationPool(PipelinePool, LaunchReadyPool):
    """One set of native worker processes for the pipelined and the registered batch drivers."""


def check_config(config: dict) -> dict:
    if set(config) != set(CONFIG_KEYS) or any(config[k] not in allowed for k, allowed in CONFIG_KEYS.items()):
        raise ValueError(f'Invalid deltacache_pipeline configuration: {config}')
    return config


def load_method_config(path: Path) -> dict:
    # The lock carries the selected configuration only; no source hashes.
    lock = json.loads(path.read_text())
    if lock.get('status') != 'LOCKED' or lock.get('method') not in LOCKED_ARMS:
        raise ValueError('A LOCKED deltacache_pipeline/deltacache record is required before confirmation')
    check_config(lock.get('config', {}))
    return lock


def run_arm(arm, config, original, optimized, parent, requests, queries, pool, reference=None):
    if arm == 'distinct_owner_batch_w4':
        return registered.execute(original, parent, requests, queries, 'legacy_parallel', 'no_new', pool, reference)
    if arm == 'distinct_owner_speculative_w4':
        return registered.execute(optimized, parent, requests, queries, 'method', 'no_new', pool, reference)
    if arm == 'parallel_reference_w4':
        return sliding_window_driver.execute(original, parent, requests, queries, 'legacy_parallel', pool,
                                           window=4, reference=reference)
    same_owner = 'chain' if arm == 'deltacache_no_speculation_w4' else config['same_owner']
    return sliding_window_driver.execute(optimized, parent, requests, queries, 'method', pool,
        window=config['window'], method=config['method'], validator=config['validator'],
        repair=config['repair'], same_owner=same_owner, coordinator=config['coordinator'], reference=reference)


def run_stream(case, *, arms, config, original, optimized, parent, requests, query_steps, pool, repeats,
               order_seed, row_fields) -> list:
    """Fresh oracle, one per-prefix audit per arm, then rotated timed repeats."""
    oracle = pilot.execute(original, parent, requests, query_steps, 'fresh', None, reference=[])
    common.dump(case / 'oracle.json', oracle)
    reference = [p['observed'] for p in oracle['prefixes']]
    for arm in arms:
        audit = run_arm(arm, config, original, optimized, parent, requests, query_steps, pool, reference)
        if audit['final_state'] != oracle['final_state'] or len(audit['prefixes']) != len(requests):
            raise RuntimeError(f'Audit differs from fresh: {arm}')
        common.dump(case / f'{arm}_audit.json', dict(final_state=audit['final_state'],
            prefixes=len(audit['prefixes']), match=True))
    rows = []
    for repeat in range(repeats):
        shift = (repeat + order_seed) % len(arms)
        for order, arm in enumerate(arms[shift:] + arms[:shift]):
            trial_started = time.perf_counter_ns()
            warm = run_arm(arm, config, original, optimized, parent, requests[:4], query_steps, pool)
            pool.rows.clear()
            pool.transferred_bytes = 0
            started = time.perf_counter_ns()
            result = run_arm(arm, config, original, optimized, parent, requests, query_steps, pool)
            call_ns = time.perf_counter_ns() - started
            trial_ns = time.perf_counter_ns() - trial_started
            if result['final_state'] != oracle['final_state'] or result['output_hashes'] != oracle['output_hashes']:
                raise RuntimeError(f'Timed output/query/final state mismatch: {arm}')
            common.dump(case / f'{arm}_repeat_{repeat}.json', {k: v for k, v in result.items() if k != 'output_hashes'})
            common.write_csv(case / f'{arm}_repeat_{repeat}_workers.csv', pool.rows)
            loop = result['elapsed_ns'] / 1e9
            rows.append(dict(**row_fields, repeat=repeat, order_index=order, arm=arm,
                validator=config['validator'], coordinator=config['coordinator'], loop_seconds=loop,
                warm_seconds=warm['elapsed_ns'] / 1e9, call_seconds=call_ns / 1e9,
                trial_with_warm_seconds=trial_ns / 1e9, allocated_gpu_loop_seconds=4 * loop,
                worker_synchronized_wall_seconds=sum(r['compute_ns'] for r in pool.rows) / 1e9,
                transferred_bytes=pool.transferred_bytes,
                result_payload_bytes=sum(r['result_bytes'] for r in pool.rows),
                prediction_cache_bytes=result.get('prediction_cache_bytes', 0),
                digest_snapshot_bytes=result.get('digest_snapshot_bytes', 0), mismatches=0))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('synthetic_smoke', 'cora', 'pubmed'), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--registry', type=Path)
    parser.add_argument('--method-config', type=Path)
    parser.add_argument('--seed-unit', type=int, choices=range(5))
    parser.add_argument('--smoke-validator', choices=CONFIG_KEYS['validator'], default='owner_scope')
    parser.add_argument('--smoke-coordinator', choices=CONFIG_KEYS['coordinator'], default='deltacache')
    parser.add_argument('--arms', nargs='+', choices=ARM_CHOICES,
                        help='subset of arms (default: the three arms of the paper)')
    args = parser.parse_args()
    smoke = args.dataset == 'synthetic_smoke'
    if not smoke and (args.registry is None or args.method_config is None or args.seed_unit is None):
        parser.error('Real confirmation needs --registry, --method-config and --seed-unit')
    if smoke and any(value is not None for value in (args.registry, args.method_config, args.seed_unit)):
        parser.error('Smoke does not consume reserved confirmation units')
    lock = None if smoke else load_method_config(args.method_config)
    registry = None if smoke else load_registry(args.registry)
    config = check_config(dict(validator=args.smoke_validator, coordinator=args.smoke_coordinator, window=4,
        same_owner='parallel', repair=True, method='no_new') if smoke else lock['config'])
    locked_name = ('deltacache' if config['coordinator'] == 'deltacache' else 'deltacache_pipeline') if smoke else lock['method']
    arms = tuple(args.arms) if args.arms else PAPER_ARMS
    if any(arm in LOCKED_ARMS and arm != locked_name for arm in arms) or len(set(arms)) != len(arms):
        parser.error(f'Locked arm must be named {locked_name!r} and arms must be unique')
    unit = None if smoke else registry['units'][args.seed_unit]
    model_seed = 41169 if smoke else unit['model_seed']
    deletions, repeats = (16, 1) if smoke else (64, 3)
    args.out.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', active_workload=None, completed_workloads=[], started_at_ns=time.time_ns())
    common.dump(args.out / 'status.json', state)
    suite_started = time.perf_counter_ns()
    try:
        common.torch.set_num_threads(4)
        loaded = common.load_dataset(args.dataset, args.data_root, split_seed=2024)
        if not smoke and loaded.manifest['dataset_tensor_sha256'] != common.EXPECTED_DATA[args.dataset]:
            raise ValueError('Dataset content differs from the evaluated version')
        settings = common.BackendConfig(dataset=args.dataset, data_root=args.data_root,
            stream_id=f'confirm-{args.dataset}-unit{args.seed_unit}', seed=model_seed, device='cuda:0',
            num_shards=4 if smoke else 20, shard_epochs=2 if smoke else 100, hidden_channels=8 if smoke else 64)
        original = common.PlainGraphEraserAdapter(settings, loaded.data)
        optimized = common.PlainGraphEraserAdapter(replace(settings, reuse_owner_predictions=True), loaded.data)
        parent, parent_ns = common.timed(original, original.initial_state)
        common.dump(args.out / 'config.json', dict(settings={**asdict(settings), 'data_root': str(args.data_root)},
            dataset_manifest=loaded.manifest, arms=arms, method_config=config, unit=unit, registry=registry,
            method_lock=lock, deletions=deletions, repeats=repeats, parent_ns=parent_ns, workloads=WORKLOADS,
            torch=common.torch.__version__, pyg=common.torch_geometric.__version__,
            scope='synthetic interface smoke' if smoke else 'predeclared independent-seed deltacache_pipeline confirmation'))
        started = time.perf_counter_ns()
        if config['coordinator'] == 'deltacache':
            from deltacache.execution import build_worker
            pool = build_worker.DeltaCacheConfirmationPool(original, [f'cuda:{i}' for i in range(4)], 4)
        else:
            pool = ConfirmationPool(original, [f'cuda:{i}' for i in range(4)], 4)
        setup_ns = time.perf_counter_ns() - started
        rows = []
        try:
            for index, workload in enumerate(WORKLOADS):
                state['active_workload'] = workload
                common.dump(args.out / 'status.json', state)
                stream_seed = 731001 + index if smoke else unit['streams'][args.dataset][workload]
                spec = pilot.CellSpec(cell_id=f'confirmation|{args.dataset}|{args.seed_unit}|{workload}',
                    kind='lifecycle', dataset=args.dataset, workload=workload, query_delete_ratio=1,
                    model_seed=model_seed, stream_seed=stream_seed)
                schedule = pilot.build_schedule(spec, parent, deletions=64)
                if len(schedule.targets) != 64 or len(schedule.query_steps) != 64:
                    raise ValueError('Incomplete fixed confirmation schedule')
                requests = tuple(pilot.DeletionRequest(f'{spec.cell_id}:{i}', i, target)
                    for i, target in enumerate(schedule.targets[:deletions]))
                case = args.out / f'stream_{index}'
                case.mkdir()
                common.dump(case / 'schedule.json', dict(workload=workload, stream_seed=stream_seed,
                    full_schedule_digest=schedule.schedule_digest, topology_digest=schedule.topology_digest,
                    requests=[asdict(r) for r in requests], queries=schedule.query_steps[:deletions]))
                print('STREAM', args.dataset, args.seed_unit, workload, flush=True)
                rows.extend(run_stream(case, arms=arms, config=config, original=original, optimized=optimized,
                    parent=parent, requests=requests, query_steps=schedule.query_steps, pool=pool,
                    repeats=repeats, order_seed=index + (args.dataset == 'pubmed') + (args.seed_unit or 0),
                    row_fields=dict(dataset=args.dataset, seed_unit=args.seed_unit, model_seed=model_seed,
                                    workload=workload, stream_seed=stream_seed)))
                common.write_csv(args.out / 'measurements.csv', rows)
                state['completed_workloads'].append(workload)
                common.dump(args.out / 'status.json', state)
        finally:
            started = time.perf_counter_ns()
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
