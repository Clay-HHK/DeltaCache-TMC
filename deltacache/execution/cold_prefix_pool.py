#!/usr/bin/env python3
"""Worker pool and window driver for projected (cold-prefix) builds and the owner-chain baseline."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import owner_chain_pool as pilot
from deltacache.workloads.schedule_registry import SCHEDULE_REGISTRY
from deltacache.core import ColdPrefixDeltaCache, ColdPrefixContext
from deltacache.core.cold_prefix import (COLD_PREFIX_SCHEMA, COLD_PREFIX_ALGORITHM, build_cold_prefix_candidate,
                                                  prepare_cold_prefix_views)
from deltacache.core.compact_prefix import pack_cold_view, unpack_cold_view

common,torch,np = pilot.common,pilot.torch,pilot.np
COMPARISONS = {
    'primary': ('legacy_parallel','optimized_delta'),
    'original': ('legacy_parallel','legacy_full','optimized_delta'),
    'optimized': ('legacy_full','optimized_parallel','optimized_delta'),
}


def worker_main(connection, backend_blob, device_text, threads):
    try:
        torch.set_num_threads(threads)
        backend=pickle.loads(backend_blob)
        backend.device=torch.device(device_text)
        torch.cuda.set_device(backend.device)
        torch.ones(1,device=backend.device).sum().item()
        service=pilot.GraphAwareDeltaCache(backend,auto_publish_query_cache=False)
        connection.send(('ready',os.getpid()))
        while True:
            operation,payload=connection.recv()
            if operation=='close':return
            if operation!='load':raise ValueError(operation)
            started=time.perf_counter_ns()
            context,view,mode,requests=pickle.loads(payload)
            if mode in ('native','native_compact') and requests[0].step < 4:
                backend._cold_tensor_digests = None
            if mode=='native_compact':
                view=unpack_cold_view(backend,view)
            connection.send(('loaded',time.perf_counter_ns()-started))
            operation,_=connection.recv()
            if operation!='go':raise ValueError(operation)
            for request in requests:
                pilot.sync(backend.device)
                torch.cuda.reset_peak_memory_stats(backend.device)
                started=time.perf_counter_ns()
                if mode in ('native','native_compact'):
                    result=build_cold_prefix_candidate(backend,context,view,request)
                elif mode in ('parallel','prefix_parallel'):
                    owner,model,_=backend.retrain_owner(view,request)
                    result=dict(request_id=request.request_id,target=request.target_node,owner=owner,
                                base_version=view.shard_versions[owner],model=model.cpu())
                    if mode=='parallel':
                        # Original owner-chain baseline: later requests on the
                        # same owner wait for the preceding training job.
                        view=service._logical_successor(view,replace(request,step=view.step),owner,model)
                else:
                    result=service._build_candidate_from_view(context,request,view)
                pilot.sync(backend.device)
                compute_ns=time.perf_counter_ns()-started
                packed=pickle.dumps(result,protocol=pickle.HIGHEST_PROTOCOL)
                row=dict(step=request.step,device=device_text,pid=os.getpid(),compute_ns=compute_ns,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(backend.device),result_bytes=len(packed))
                connection.send(('result',request.step,packed,row))
    except BaseException:
        try:connection.send(('error',traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
    finally:connection.close()


class NativePool(pilot.OwnerPool):
    def __init__(self,backend,devices,threads):
        self.transport_backend=backend
        self.workers,self.cache,self.rows=[],{},[]
        self.pending=set()
        self.transferred_bytes=0
        context=mp.get_context('spawn')
        blob=pickle.dumps(backend,protocol=pickle.HIGHEST_PROTOCOL)
        try:
            for device in devices:
                parent,child=context.Pipe()
                process=context.Process(target=worker_main,args=(child,blob,device,threads))
                process.start();child.close()
                self.workers.append((process,parent))
            for _,connection in self.workers:self.receive(connection,'ready')
        except BaseException:
            self.close();raise

    def start_prepared(self,context,views,requests,mode):
        if self.pending or self.cache or not 1<=len(requests)<=len(self.workers):
            raise RuntimeError('Pool is not drained or batch has invalid size')
        self.active=[c for _,c in self.workers[:len(requests)]]
        self.pending={r.step for r in requests}
        for connection,view,request in zip(self.active,views,requests):
            if mode=='native_compact':
                cpu_context,cpu_view=context,pack_cold_view(self.transport_backend,view)
            else:
                cpu_context,cpu_view=pilot._cpu_transfer_snapshot(context,view)
            packed=pickle.dumps((cpu_context,cpu_view,mode,[request]),protocol=pickle.HIGHEST_PROTOCOL)
            self.transferred_bytes+=len(packed)
            connection.send(('load',packed))
        for connection in self.active:self.receive(connection,'loaded')
        for connection in self.active:connection.send(('go',None))


def execute(backend,parent,requests,queries,arm,pool,reference=None,transport='compact'):
    if arm in ('legacy_full','legacy_parallel'):
        backend.reset_prediction_cache()
        if backend.config.reuse_owner_predictions:
            raise ValueError('Original controls must not enable prediction reuse')
        return pilot.execute(backend,parent,requests,queries,'full' if arm=='legacy_full' else 'parallel',pool,reference=reference)
    if arm not in ('optimized_parallel','optimized_delta') or pool.pending or pool.cache:
        raise ValueError('Unsupported arm or undrained pool')
    phases,prefixes,outputs=[],[],[]
    service=ColdPrefixDeltaCache(backend,auto_publish_query_cache=False)
    native=arm=='optimized_delta'
    def measure(step,phase,fn):
        result,ns=common.timed(backend,fn)
        phases.append(dict(step=step,phase=phase,duration_ns=ns))
        return result
    common.sync(backend);started=time.perf_counter_ns()
    backend.reset_prediction_cache()
    pool.transport_backend._cold_tensor_digests = None
    state=measure(-1,'state_init',lambda: service.initial_state(parent,dataset_sha256=parent.data._e1_dataset_sha256)
                  if native else backend.clone_state(parent))
    view=service.logical_state_view(state) if native else state
    measure(-1,'prediction_cache_init',lambda: backend.ensemble_output(view))
    for offset in range(0,len(requests),4):
        batch=requests[offset:offset+4]
        if native:
            views=measure(offset,'prefix_planning',lambda: service.prepare_prefix_batch(state,batch))
            context=ColdPrefixContext.from_state(state)
        else:
            views=measure(offset,'prefix_planning',lambda: prepare_cold_prefix_views(backend,state,batch))
            context=None
        mode=('native_compact' if transport=='compact' else 'native') if native else 'prefix_parallel'
        measure(offset,'transfer_dispatch',lambda: pool.start_prepared(context,views,batch,mode))
        for request in batch:
            result=measure(request.step,'worker_wait',lambda: pool.get(request.step))
            if native:
                transition=measure(request.step,'validate_encode_commit_ensemble',lambda: service.apply_prefix_candidate(state,request,result))
                state,output=transition.next_state,transition.output
            else:
                state=measure(request.step,'commit',lambda: pilot.advance_owner(service,state,request,result))
                output=measure(request.step,'ensemble',lambda: backend.ensemble_output(state))
            groups=measure(request.step,'materialize_serve',lambda: tuple(
                np.ascontiguousarray(output.probabilities[np.asarray(nodes,dtype=np.int64)]).copy() for nodes in queries[request.step]))
            outputs.append((output.probabilities,groups))
            if reference is not None:
                current=service.logical_state_view(state) if native else state
                observed=dict(state=pilot.backend_state_fingerprint(current),output=pilot.probability_output_sha256(output.probabilities),
                              queries=[pilot.probability_output_sha256(x) for x in groups])
                if observed!=reference[request.step]:raise RuntimeError(f'Prefix mismatch {arm} {request.step}')
                prefixes.append(dict(step=request.step,observed=observed,match=True))
        if pool.pending or pool.cache:raise RuntimeError('Unconsumed worker result')
        if native:state=measure(batch[-1].step,'fold',lambda: service.fold(state))
    common.sync(backend);elapsed=time.perf_counter_ns()-started
    current=service.logical_state_view(state) if native else state
    return dict(elapsed_ns=elapsed,phases=phases,prefixes=prefixes,
        final_state=pilot.backend_state_fingerprint(current),
        output_hashes=[dict(output=pilot.probability_output_sha256(p),queries=[pilot.probability_output_sha256(x) for x in q]) for p,q in outputs],
        model_evaluations=backend._owner_prediction_cache.model_evaluations,
        prediction_cache_bytes=backend._owner_prediction_cache.payload_bytes,
        digest_snapshot_bytes=backend._cold_tensor_digests.snapshot_bytes,
        digest_cache_hits=backend._cold_tensor_digests.hits,
        digest_cache_misses=backend._cold_tensor_digests.misses)
