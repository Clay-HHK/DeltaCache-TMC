#!/usr/bin/env python3
"""Other backends and larger graphs (Table "Time per stream on other backends and larger graphs").

One invocation covers one dataset, one model seed and one query-to-delete ratio
over the four fixed streams. Arms:
  reference               sequential reference execution, one GPU
  query_reuse_only        sequential, with per-owner prediction reuse, one GPU
  parallel_reference_w4   parallel reference execution, W=4, four GPUs
  transition_reuse_only   DeltaCache without prediction reuse, four GPUs
  deltacache              the full method, four GPUs
Every arm is audited per prefix against the oracle; every timed run must match
it on the final state and on all outputs and queries.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import sliding_window_driver
from experiments import end_to_end as confirmation
from deltacache.workloads.seed_registry import WORKLOADS

common, pilot = native.common, native.pilot
ARMS = ('reference', 'query_reuse_only', 'parallel_reference_w4', 'transition_reuse_only', 'deltacache')
ONE_GPU = ('reference', 'query_reuse_only')
PAPER_SEEDS = (41169, 43149, 56930)
# GraphRevoker aggregates owners with parent-frozen weights; the per-owner prediction cache admits only the
# mean ensemble, so deltacache runs there without prediction reuse (arm transition_reuse_only).
GRAPHREVOKER_ARMS = ('reference', 'parallel_reference_w4', 'transition_reuse_only')


def run_arm(arm, config, original, optimized, parent, requests, queries, pool, reference=None):
    if arm == 'reference':
        return pilot.execute(original, parent, requests, queries, 'fresh', None, reference=reference)
    if arm == 'query_reuse_only':
        optimized.reset_prediction_cache()
        return pilot.execute(optimized, parent, requests, queries, 'fresh', None, reference=reference)
    if arm == 'parallel_reference_w4':
        return sliding_window_driver.execute(original, parent, requests, queries, 'legacy_parallel', pool,
                                           window=4, reference=reference)
    backend = optimized if arm == 'deltacache' else original
    return sliding_window_driver.execute(backend, parent, requests, queries, 'method', pool,
        window=config['window'], method=config['method'], validator=config['validator'], repair=config['repair'],
        same_owner=config['same_owner'], coordinator=config['coordinator'], reference=reference,
        decomposition=arm == 'transition_reuse_only')


def run_stream(case, *, arms, config, original, optimized, parent, requests, query_steps, pool, repeats,
               order_seed, row_fields) -> list:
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
            if pool.rows:  # the one-GPU arms run in process and record no worker rows
                common.write_csv(case / f'{arm}_repeat_{repeat}_workers.csv', pool.rows)
            loop = result['elapsed_ns'] / 1e9
            gpus = 1 if arm in ONE_GPU else 4
            rows.append(dict(**row_fields, repeat=repeat, order_index=order, arm=arm, gpus=gpus, loop_seconds=loop,
                warm_seconds=warm['elapsed_ns'] / 1e9, call_seconds=call_ns / 1e9,
                trial_with_warm_seconds=trial_ns / 1e9, allocated_gpu_loop_seconds=gpus * loop,
                phase_sum_seconds=result.get('phase_sum_ns', 0) / 1e9,
                worker_synchronized_wall_seconds=sum(r['compute_ns'] for r in pool.rows) / 1e9,
                transferred_bytes=pool.transferred_bytes,
                result_payload_bytes=sum(r['result_bytes'] for r in pool.rows),
                constructed=result.get('constructed', result.get('built', 0)),
                realized_reuse=result.get('realized_reuse', result.get('candidate', 0)),
                invalidated=result.get('invalidated_candidates', result.get('invalid_fallback', 0)),
                prediction_cache_bytes=result.get('prediction_cache_bytes', 0),
                digest_snapshot_bytes=result.get('digest_snapshot_bytes', 0), mismatches=0))
    return rows


def stream_seeds(path: Path, dataset: str, model_seed: int, q: int) -> dict:
    streams = json.loads(path.read_text())['streams'][dataset][str(model_seed)][str(q)]
    if set(streams) != set(WORKLOADS):
        raise ValueError('Paper stream map does not cover the four registered workloads')
    return {w: int(s) for w, s in streams.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('synthetic_smoke', 'cora', 'pubmed', 'coauthor_cs', 'coauthor_physics'),
                        required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--method-config', type=Path)
    parser.add_argument('--paper-streams', type=Path)
    parser.add_argument('--model-seed', type=int, default=41169)
    parser.add_argument('--query-delete-ratio', type=int, choices=(1, 10), default=1)
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--workloads', nargs='+', choices=WORKLOADS)
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--model-arch', choices=('gcn', 'sage'), default='gcn')
    parser.add_argument('--backend', choices=('plain', 'graphrevoker'), default='plain')
    parser.add_argument('--streams-from', choices=('cora', 'pubmed'),
                        help='reuse the stream seeds of this dataset')
    args = parser.parse_args()
    smoke = args.dataset == 'synthetic_smoke'
    if not smoke and (args.method_config is None or args.paper_streams is None or args.model_seed not in PAPER_SEEDS):
        parser.error('Real runs need --method-config, --paper-streams and a paper model seed')
    lock = None if smoke else confirmation.load_method_config(args.method_config)
    if lock is not None and lock['method'] != 'deltacache':
        parser.error('The paper rerun uses the locked deltacache method')
    config = confirmation.check_config(dict(validator='owner_scope', coordinator='deltacache', window=4,
        same_owner='parallel', repair=True, method='no_new') if smoke else lock['config'])
    arms = tuple(args.arms) if args.arms else (GRAPHREVOKER_ARMS if args.backend == 'graphrevoker' else ARMS)
    if args.backend == 'graphrevoker' and not set(arms) <= set(GRAPHREVOKER_ARMS):
        parser.error('GraphRevoker supports only arms without per-owner prediction reuse: ' + ' '.join(GRAPHREVOKER_ARMS))
    workloads = tuple(args.workloads) if args.workloads else WORKLOADS
    q = args.query_delete_ratio
    deletions = 16 if smoke else 64
    repeats = args.repeats or (1 if smoke else 3)
    seeds = ({w: 731001 + i for i, w in enumerate(WORKLOADS)} if smoke
             else stream_seeds(args.paper_streams, args.streams_from or args.dataset, args.model_seed, q))
    args.out.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', active_workload=None, completed_workloads=[], started_at_ns=time.time_ns())
    common.dump(args.out / 'status.json', state)
    suite_started = time.perf_counter_ns()
    try:
        common.torch.set_num_threads(4)
        loaded = common.load_dataset(args.dataset, args.data_root, split_seed=2024)
        if (args.dataset in common.EXPECTED_DATA
                and loaded.manifest['dataset_tensor_sha256'] != common.EXPECTED_DATA[args.dataset]):
            raise ValueError('Dataset content differs from the evaluated version')
        settings = common.BackendConfig(dataset=args.dataset, data_root=args.data_root,
            stream_id=f'paper-rerun-{args.dataset}-m{args.model_seed}-q{q}', seed=args.model_seed, device='cuda:0',
            num_shards=4 if smoke and args.model_arch == 'gcn' and args.backend == 'plain' else 20, model_arch=args.model_arch, shard_epochs=2 if smoke else 100, hidden_channels=8 if smoke else 64)
        if args.backend == 'graphrevoker':
            if args.model_arch != 'gcn':
                raise ValueError('GraphRevoker uses GCN owners')
            from deltacache.backends.injected import GraphRevokerAdapter as adapter
        elif args.model_arch == 'sage':
            from deltacache.backends.variants import SagePlainGraphEraserAdapter as adapter
        else:
            adapter = common.PlainGraphEraserAdapter
        original = adapter(settings, loaded.data)
        optimized = (None if args.backend == 'graphrevoker'
                     else adapter(replace(settings, reuse_owner_predictions=True), loaded.data))
        parent, parent_ns = common.timed(original, original.initial_state)
        common.dump(args.out / 'config.json', dict(settings={**asdict(settings), 'data_root': str(args.data_root)},
            dataset_manifest=loaded.manifest, arms=arms, method_config=config, method_lock=lock, model_seed=args.model_seed,
            query_delete_ratio=q, stream_seeds=seeds, streams_from=args.streams_from, model_arch=args.model_arch, backend=args.backend, deletions=deletions, repeats=repeats, parent_ns=parent_ns,
            workloads=workloads, torch=common.torch.__version__, pyg=common.torch_geometric.__version__,
            scope='synthetic interface smoke' if smoke else 'backends and graphs'))
        from deltacache.execution import build_worker
        started = time.perf_counter_ns()
        pool = build_worker.DeltaCacheConfirmationPool(original, [f'cuda:{i}' for i in range(4)], 4)
        setup_ns = time.perf_counter_ns() - started
        rows = []
        try:
            for index, workload in enumerate(workloads):
                state['active_workload'] = workload
                common.dump(args.out / 'status.json', state)
                spec = pilot.CellSpec(cell_id=f'paper-rerun|{args.dataset}|m{args.model_seed}|q{q}|{workload}',
                    kind='lifecycle', dataset=args.dataset, workload=workload, query_delete_ratio=q,
                    model_seed=args.model_seed, stream_seed=seeds[workload])
                schedule = pilot.build_schedule(spec, parent, deletions=64)
                if len(schedule.targets) != 64 or len(schedule.query_steps) != 64:
                    raise ValueError('Incomplete fixed schedule')
                requests = tuple(pilot.DeletionRequest(f'{spec.cell_id}:{i}', i, target)
                                 for i, target in enumerate(schedule.targets[:deletions]))
                case = args.out / f'stream_{index}'
                case.mkdir()
                common.dump(case / 'schedule.json', dict(workload=workload, stream_seed=seeds[workload],
                    query_delete_ratio=q, full_schedule_digest=schedule.schedule_digest,
                    topology_digest=schedule.topology_digest, requests=[asdict(r) for r in requests],
                    queries=schedule.query_steps[:deletions]))
                print('STREAM', args.dataset, args.model_seed, q, workload, flush=True)
                rows.extend(run_stream(case, arms=arms, config=config, original=original, optimized=optimized,
                    parent=parent, requests=requests, query_steps=schedule.query_steps, pool=pool, repeats=repeats,
                    order_seed=index + (args.dataset == 'pubmed') + PAPER_SEEDS.index(args.model_seed)
                    if args.model_seed in PAPER_SEEDS else index,
                    row_fields=dict(dataset=args.dataset, model_seed=args.model_seed, query_delete_ratio=q,
                                    workload=workload, stream_seed=seeds[workload])))
                common.write_csv(args.out / 'measurements.csv', rows)
                state['completed_workloads'].append(workload)
                common.dump(args.out / 'status.json', state)
        finally:
            started = time.perf_counter_ns()
            pool.close()
            teardown_ns = time.perf_counter_ns() - started
        state.update(status='COMPLETE', active_workload=None, rows=len(rows), parent_ns=parent_ns,
                     pool_setup_ns=setup_ns, pool_teardown_ns=teardown_ns,
                     suite_wall_ns=time.perf_counter_ns() - suite_started)
    except BaseException as error:
        state.update(status='FAILED', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        common.dump(args.out / 'status.json', state)


if __name__ == '__main__':
    main()
