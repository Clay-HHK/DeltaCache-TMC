#!/usr/bin/env python3
"""Calibrates the online request rate on parallel reference throughput (--calibrate).

The same runner also times fixed or arrival-driven traces for the fixed-window
drivers. Output hashes are computed inside the loop to bound memory on long
traces. Optional resource instrumentation is diagnostic, not a timing result.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
import statistics
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import visible_window_driver as execution
from deltacache.execution.visible_window_pool import VisiblePool
from deltacache.backends.variants import ParameterizedPlainGraphEraserAdapter
from deltacache.workloads.online_traces import DEVELOPMENT_SEEDS, arrivals, queries, targets, trace_seeds, registry
from deltacache.execution.distinct_owner_batch import check_method_lock

native, common, pilot = execution.native, execution.common, execution.pilot


def fresh_oracle(backend, parent, requests, query_steps):
    """Independent sequential transitions; hash each prefix without retaining arrays."""
    if len(requests)!=len(query_steps) or [r.step for r in requests]!=list(range(len(requests))) or not requests:
        raise ValueError('Fresh oracle requires complete ordered request/query coverage')
    state=backend.clone_state(parent)
    prefixes, hashes = [], []
    started=time.perf_counter_ns()
    for request,groups in zip(requests,query_steps):
        transition=backend.fresh_unlearn(state,request)
        state,output=transition.next_state,transition.output
        observed=dict(state=pilot.backend_state_fingerprint(state),
            output=pilot.probability_output_sha256(output.probabilities),
            queries=[pilot.probability_output_sha256(native.np.ascontiguousarray(
                output.probabilities[native.np.asarray(nodes,dtype=native.np.int64)]).copy()) for nodes in groups])
        prefixes.append(dict(step=request.step,observed=observed))
        hashes.append(dict(output=observed['output'],queries=observed['queries']))
    return dict(prefixes=prefixes,output_hashes=hashes,final_state=pilot.backend_state_fingerprint(state),
                elapsed_ns=time.perf_counter_ns()-started,scope='sequential fresh audit, not performance timing')


def read_calibration(path: Path, dataset_sha: str) -> dict:
    value=json.loads(path.read_text())
    if (value.get('status')!='COMPLETE'
            or value.get('dataset_tensor_sha256')!=dataset_sha or value.get('dataset')!='pubmed'
            or (value.get('window'),value.get('workers'),value.get('shards'))!=(4,4,20)
            or value.get('deletions')!=64 or value.get('repeats')!=3 or value.get('model_seed')!=41169
            or value.get('shard_epochs')!=100 or value.get('stream_output_hashes') is not True):
        raise ValueError('Need complete matched baseline calibration before online timing')
    durations=value.get('loop_seconds',[])
    rate=value.get('reference_requests_per_second',0)
    if (len(durations)!=3 or not all(math.isfinite(x) and x>0 for x in durations)
            or not math.isfinite(rate) or rate<=0 or not math.isclose(rate,64/statistics.mean(durations),rel_tol=1e-12)):
        raise ValueError('Calibration throughput disagrees with its raw durations')
    status=json.loads((path.parent/'status.json').read_text())
    if status.get('status')!='COMPLETE' or status.get('rows')!=3:
        raise ValueError('Calibration job itself is not complete')
    for repeat,seconds in enumerate(durations):
        run=json.loads((path.parent/'stream_0'/f'legacy_parallel_repeat_{repeat}.json').read_text())
        if run['elapsed_ns']/1e9!=seconds:
            raise ValueError('Calibration durations differ from the saved baseline runs')
    config=json.loads((path.parent/'config.json').read_text())
    if config.get('scope')!='baseline calibration' or config.get('episode')!=991:
        raise ValueError('Calibration must use the predeclared independent episode991')
    gold=json.loads((path.parent/'stream_0/oracle.json').read_text())
    for repeat in range(3):
        run=json.loads((path.parent/'stream_0'/f'legacy_parallel_repeat_{repeat}.json').read_text())
        if run.get('output_hashes')!=gold.get('output_hashes') or run.get('final_state')!=gold.get('final_state'):
            raise ValueError('Calibration baseline no longer matches saved fresh evidence')
    return value


def latency_summary(result):
    timeline=result['timeline']
    rows=[r for r in timeline if r['arrival_ns'] is not None]
    summary=dict(requests=len(timeline),throughput_requests_per_second=len(timeline)/(result['elapsed_ns']/1e9))
    if rows:
        for key in ('queue_wait_ns','commit_latency_ns','query_latency_ns'):
            for percentile in (50,95,99):
                summary[f'{key[:-3]}_p{percentile}_seconds']=float(native.np.percentile([r[key] for r in rows],percentile))/1e9
        summary.update(max_arrived_uncommitted=max(r['arrived_uncommitted_after_query'] for r in rows),
            arrival_horizon_seconds=rows[-1]['arrival_ns']/1e9,
            realized_arrival_rate=len(rows)/(rows[-1]['arrival_ns']/1e9) if rows[-1]['arrival_ns'] else None,
            drain_after_last_arrival_seconds=(rows[-1]['query_complete_ns']-rows[-1]['arrival_ns'])/1e9)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dataset',choices=('synthetic_smoke','cora','pubmed','ogbn_arxiv','coauthor_cs'),required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--workloads',nargs='+',choices=('uniform','repeated','hot90'),default=['uniform','repeated'])
    parser.add_argument('--window',type=int,choices=(1,2,4,8),default=4)
    parser.add_argument('--workers',type=int,choices=(1,2,4),default=4)
    parser.add_argument('--shards',type=int,choices=(10,20,40),default=20)
    parser.add_argument('--model-seed',type=int,choices=DEVELOPMENT_SEEDS,default=41169)
    parser.add_argument('--episode',type=int,default=0)
    parser.add_argument('--deletions',type=int,choices=(7,16,64,256,512),default=16)
    parser.add_argument('--repeats',type=int,choices=(1,3),default=1)
    parser.add_argument('--development',action='store_true')
    parser.add_argument('--method-config',type=Path)
    parser.add_argument('--method',choices=('full','no_new'),default='full')
    parser.add_argument('--arrival-pattern',choices=('offline','poisson','burst'),default='offline')
    parser.add_argument('--load-ratio',type=float,choices=(.25,.8,1.1),default=.8)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--calibrate',action='store_true')
    parser.add_argument('--resource-diagnostic',action='store_true')
    parser.add_argument('--diagnostic-arm',choices=('legacy_parallel','method'))
    parser.add_argument('--profile',action='store_true')
    args=parser.parse_args()
    smoke=args.dataset=='synthetic_smoke'
    if len(set(args.workloads))!=len(args.workloads) or args.episode<0:
        parser.error('Workloads must be distinct; episode must be nonnegative')
    if not smoke and not args.development and not args.calibrate and args.method_config is None:
        parser.error('Real formal measurements require a matching method lock')
    if args.development and args.method_config:
        parser.error('Development and final method lock are distinct modes')
    if args.calibrate and (args.dataset!='pubmed' or args.workloads!=['uniform'] or
            (args.window,args.workers,args.shards,args.deletions,args.repeats,args.model_seed)!=(4,4,20,64,3,41169)
            or args.arrival_pattern!='offline' or args.resource_diagnostic or args.episode!=991):
        parser.error('Calibration is fixed PubMed/uniform/W4/P4/S20/64 requests/3 repeats/old seed/episode991')
    if not smoke and args.arrival_pattern!='offline' and (args.dataset!='pubmed' or args.calibration is None):
        parser.error('Online measurements require PubMed and common baseline calibration')
    if args.resource_diagnostic and args.repeats!=1:
        parser.error('Resource diagnostics are separate one-pass records')
    if args.resource_diagnostic != bool(args.diagnostic_arm) or (args.profile and not args.resource_diagnostic):
        parser.error('Resource diagnostics require one explicit arm per process; profiling requires diagnostic mode')
    if args.profile and args.deletions>16:
        parser.error('Profiler is restricted to representative <=16-request diagnostics')
    lock=check_method_lock(args.method_config) if args.method_config else None
    method=lock['method'] if lock else args.method
    args.out.mkdir(parents=True,exist_ok=False)
    state=dict(status='RUNNING',active_workload=None,completed_workloads=[],started_at_ns=time.time_ns())
    common.dump(args.out/'status.json',state)
    suite_started=time.perf_counter_ns()
    try:
        common.torch.set_num_threads(4)
        loaded=common.load_dataset(args.dataset,args.data_root,split_seed=2024)
        if args.dataset in common.EXPECTED_DATA and loaded.manifest['dataset_tensor_sha256']!=common.EXPECTED_DATA[args.dataset]:
            raise ValueError('Dataset content differs from the evaluated version')
        config=common.BackendConfig(dataset=args.dataset,data_root=str(args.data_root),
            stream_id=f'service-{args.dataset}-{args.model_seed}',seed=args.model_seed,device='cuda:0',
            num_shards=args.shards,shard_epochs=2 if smoke else 100,hidden_channels=8 if smoke else 64)
        original=ParameterizedPlainGraphEraserAdapter(config,loaded.data)
        optimized=ParameterizedPlainGraphEraserAdapter(replace(config,reuse_owner_predictions=True),loaded.data)
        parent,parent_ns=common.timed(original,original.initial_state)
        calibration=(read_calibration(args.calibration,loaded.manifest['dataset_tensor_sha256'])
                     if args.calibration else None)
        common.dump(args.out/'config.json',dict(settings=asdict(config),dataset_manifest=loaded.manifest,
            driver='service-outer/v1',method=method,method_lock=lock,protocol=registry(),
            window=args.window,workers=args.workers,shards=args.shards,episode=args.episode,
            deletions=args.deletions,repeats=args.repeats,workloads=args.workloads,
            parent_ns=parent_ns,arrival_pattern=args.arrival_pattern,load_ratio=args.load_ratio,
            calibration=calibration,resource_diagnostic=args.resource_diagnostic,
            diagnostic_arm=args.diagnostic_arm,profile=args.profile,
            stream_output_hashes=True,scope='synthetic smoke' if smoke else
                'baseline calibration' if args.calibrate else 'development' if args.development else 'locked-method evaluation'))
        pool_type=VisiblePool
        if args.resource_diagnostic:
            from deltacache.execution.profiled_pool import ResourcePool
            pool_type=ResourcePool
        pool_started=time.perf_counter_ns()
        pool=pool_type(original,[f'cuda:{i}' for i in range(args.workers)],4)
        setup_ns=time.perf_counter_ns()-pool_started
        measurements=[]
        try:
            for index,workload in enumerate(args.workloads):
                state['active_workload']=workload;common.dump(args.out/'status.json',state)
                seeds=trace_seeds(args.dataset,args.model_seed,workload,991 if args.calibrate else args.episode)
                selected=targets(parent.data.train_mask.numpy(),parent.shard_assignment.numpy(),
                    count=args.deletions,workload=workload,stream_seed=seeds['targets'])
                query_steps=queries(parent.data.test_mask.nonzero(as_tuple=True)[0].numpy(),
                    count=args.deletions,query_seed=seeds['queries'])
                requests=tuple(pilot.DeletionRequest(f'service:{workload}:{args.episode}:{i}:{target}',i,target)
                    for i,target in enumerate(selected))
                offsets=None
                if args.arrival_pattern!='offline':
                    rate=(8.0 if smoke else calibration['reference_requests_per_second'])*args.load_ratio
                    offsets=arrivals(count=args.deletions,rate=rate,pattern=args.arrival_pattern,arrival_seed=seeds['arrivals'])
                case=args.out/f'stream_{index}';case.mkdir()
                common.dump(case/'schedule.json',dict(workload=workload,seeds=seeds,
                    requests=[asdict(r) for r in requests],queries=query_steps,arrival_offsets_ns=offsets,
                    schedule_digest=hashlib.sha256(native.np.asarray(selected,dtype='<i8').tobytes()).hexdigest()))
                print('ORACLE',args.dataset,workload,args.window,args.workers,args.shards,flush=True)
                gold=fresh_oracle(original,parent,requests,query_steps)
                common.dump(case/'oracle.json',gold)
                reference=[r['observed'] for r in gold['prefixes']]
                arms=((args.diagnostic_arm,) if args.resource_diagnostic else
                      ('legacy_parallel',) if args.calibrate else ('legacy_parallel','method'))
                for arm in arms:
                    # Audit omits idle arrival delays. Timed online trajectories
                    # still check all outputs/final state; CPU/GPU interface gates
                    # cover per-prefix state correctness under partial admissions.
                    audit=execution.execute(original if arm=='legacy_parallel' else optimized,
                        parent,requests,query_steps,arm,pool,window=args.window,method=method,
                        reference=reference,stream_output_hashes=True)
                    common.dump(case/f'{arm}_audit.json',audit)
                for repeat in range(args.repeats):
                    shift=(repeat+index+args.episode+(args.dataset=='pubmed'))%len(arms)
                    for order,arm in enumerate(arms[shift:]+arms[:shift]):
                        backend=original if arm=='legacy_parallel' else optimized
                        trial_started=time.perf_counter_ns()
                        warm=execution.execute(backend,parent,requests[:4],query_steps,arm,pool,
                            window=args.window,method=method,stream_output_hashes=True)
                        pool.rows.clear();pool.transferred_bytes=0
                        if backend.device.type=='cuda':common.torch.cuda.reset_peak_memory_stats(backend.device)
                        with ExitStack() as cleanup:
                            if args.resource_diagnostic:
                                from deltacache.execution.gpu_telemetry import ResourceSampler, DeviceTrace, activity_summary
                                sampler=ResourceSampler([os.getpid()]+[p.pid for p,_ in pool.workers],range(args.workers)).start()
                                cleanup.callback(lambda: common.dump(case/f'{arm}_repeat_{repeat}_resource_samples.json',sampler.stop()))
                            if args.profile:
                                trace_dir=case/f'{arm}_repeat_{repeat}_traces'
                                pool.start_profile(trace_dir);cleanup.callback(pool.stop_profile)
                                coordinator_trace=DeviceTrace(trace_dir/'coordinator.trace.json',True).start()
                                cleanup.callback(coordinator_trace.stop)
                            call_started=time.perf_counter_ns()
                            run=execution.execute(backend,parent,requests,query_steps,arm,pool,
                                window=args.window,method=method,arrival_offsets_ns=offsets,stream_output_hashes=True)
                            call_ns=time.perf_counter_ns()-call_started
                        trial_ns=time.perf_counter_ns()-trial_started
                        if args.profile:
                            try:activity=activity_summary(trace_dir)
                            except (ValueError,KeyError,OSError) as error:
                                activity=dict(status='UNAVAILABLE',error=repr(error),scope='Raw traces retained; no substitution by worker wall')
                            common.dump(case/f'{arm}_repeat_{repeat}_gpu_activity.json',activity)
                        if run['final_state']!=gold['final_state'] or run['output_hashes']!=gold['output_hashes']:
                            raise RuntimeError('Service output/query/final state differs from fresh')
                        common.dump(case/f'{arm}_repeat_{repeat}.json',run)
                        common.write_csv(case/f'{arm}_repeat_{repeat}_workers.csv',pool.rows)
                        seconds=run['elapsed_ns']/1e9
                        row=dict(dataset=args.dataset,workload=workload,seed=args.model_seed,episode=args.episode,
                            window=args.window,workers=args.workers,shards=args.shards,repeat=repeat,order=order,
                            arm=arm,method=method,loop_seconds=seconds,warm_seconds=warm['elapsed_ns']/1e9,
                            call_seconds=call_ns/1e9,trial_with_warm_seconds=trial_ns/1e9,
                            configured_device_seconds=args.workers*seconds,reserved_four_t4_seconds=4*seconds,
                            worker_synchronized_wall_seconds=sum(r['compute_ns'] for r in pool.rows)/1e9,
                            transfer_bytes=pool.transferred_bytes,result_bytes=sum(r['result_bytes'] for r in pool.rows),
                            coordinator_peak_allocated_bytes=common.torch.cuda.max_memory_allocated(backend.device),
                            prediction_cache_bytes=run['prediction_cache_bytes'],digest_snapshot_bytes=run['digest_snapshot_bytes'],
                            constructed=run['constructed'],realized_reuse=run['realized_reuse'],
                            invalidated_candidates=0,unused_candidates=0,cancelled_candidates=0,mismatches=0,
                            resource_diagnostic=args.resource_diagnostic,**latency_summary(run))
                        measurements.append(row);common.write_csv(args.out/'measurements.csv',measurements)
                        print(json.dumps(row),flush=True)
                state['completed_workloads'].append(workload);common.dump(args.out/'status.json',state)
        finally:
            started=time.perf_counter_ns();pool.close();teardown_ns=time.perf_counter_ns()-started
        if args.calibrate:
            durations=[r['loop_seconds'] for r in measurements]
            common.dump(args.out/'calibration.json',dict(status='COMPLETE',
                dataset=args.dataset,dataset_tensor_sha256=loaded.manifest['dataset_tensor_sha256'],
                window=4,workers=4,shards=20,deletions=64,repeats=3,model_seed=41169,shard_epochs=100,
                stream_output_hashes=True,loop_seconds=durations,
                reference_requests_per_second=64/statistics.mean(durations),
                scope='Separate episode991 uniform baseline throughput; common rate for both online arms'))
        state.update(status='COMPLETE',rows=len(measurements),pool_setup_ns=setup_ns,pool_teardown_ns=teardown_ns,
            suite_wall_ns=time.perf_counter_ns()-suite_started)
    except BaseException as error:
        state.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());raise
    finally:common.dump(args.out/'status.json',state)


if __name__=='__main__':main()
