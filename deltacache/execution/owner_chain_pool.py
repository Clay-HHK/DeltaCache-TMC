#!/usr/bin/env python3
"""Parallel reference execution: distinct owners run concurrently, one owner runs as a chain.

Workers return owner models and never replace the committed state. With
arm='fresh' the same function is sequential reference execution on one GPU,
which also provides the audit oracle. All arms serve the same outputs after
each commit.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import pickle
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import runner_common as common
from deltacache.execution.owner_version_cache import OwnerVersionCache
from deltacache.execution.component_engine import _cpu_transfer_snapshot
from deltacache.workloads.stream_cells import CellSpec, build_schedule
from deltacache.core import BatchDisposition, CommitRoute, GraphAwareDeltaCache
from deltacache.core.oracle import backend_state_fingerprint
from deltacache.core.canonical import probability_output_sha256
from deltacache.state.contracts import DeletionRequest

torch = common.torch
np = common.np
ARMS = ("fresh", "parallel", "counter", "full")
STREAMS = ("formal-uniform-owner-quartet-v2", "formal-repeated-owner-quartet-v2")
SEEDS = {
    "cora": (10095494375361337305, 592466960456700900),
    "pubmed": (6600643237681125961, 1627859602754029221),
    "synthetic_smoke": (501, 502),
}
HISTORICAL_SCHEDULE = {
    "cora": ("e93925c664941ab32dc9dcc416227580e3f85cc30efa3f9637c96d5a6e8f98b0", "6611d29161d79b8ed57a305f9ced787d5284b5e4a673ab483364a54216c41dd0"),
    "pubmed": ("badec15a0b938a27ebece3fbb1218d93bb5bbec3e368d1f03a3af699422c41cc", "31c88de6e9cb3b9fb9ebb02efc2534cd60a9951ce2f3111f87fe278aa64abbe2"),
}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def owner_jobs(backend, view, requests):
    """Order each owner's subsequence; visible window contains <=4 requests."""
    if len(requests) > 4 or len({r.target_node for r in requests}) != len(requests):
        raise ValueError("Window must contain at most four unique targets")
    jobs = {}
    for request in requests:
        if not bool(view.data.train_mask[request.target_node]):
            raise ValueError("Only retained training nodes are independent in this backend")
        jobs.setdefault(backend.owner_shard(view, request.target_node), []).append(request)
    return list(jobs.values())


def advance_owner(service, current, request, result):
    """Commit an owner-only result, retaining all other canonical owners."""
    owner = service.backend.owner_shard(current, request.target_node)
    if (result["request_id"], result["target"], result["owner"], result["base_version"]) != (
            request.request_id, request.target_node, owner, current.shard_versions[owner]):
        raise ValueError("Owner result binding/version mismatch")
    return service._logical_successor(current, request, owner, result["model"])


def worker_main(connection, backend_blob, device_text, threads):
    try:
        torch.set_num_threads(threads)
        backend = pickle.loads(backend_blob)
        backend.device = torch.device(device_text)
        if backend.device.type == "cuda":
            torch.cuda.set_device(backend.device)
            torch.ones(1, device=backend.device).sum().item()
        service = GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
        connection.send(("ready", os.getpid()))
        while True:
            operation, payload = connection.recv()
            if operation == "close":
                return
            if operation != "load":
                raise ValueError(operation)
            started = time.perf_counter_ns()
            state, view, mode, requests = pickle.loads(payload)
            connection.send(("loaded", time.perf_counter_ns() - started))
            operation, _ = connection.recv()
            if operation != "go":
                raise ValueError(operation)
            local = view
            for request in requests:
                sync(backend.device)
                if backend.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(backend.device)
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                started = time.perf_counter_ns()
                if mode == "parallel":
                    owner, model, _ = backend.retrain_owner(local, request)
                    result = {"request_id": request.request_id, "target": request.target_node,
                              "owner": owner, "base_version": local.shard_versions[owner], "model": model.cpu()}
                    # Worker state tracks only this owner's local chain. Global
                    # request steps are assigned solely at coordinator commit.
                    local = service._logical_successor(local, replace(request, step=local.step), owner, model)
                else:
                    result = service._build_candidate_from_view(state, request, view)
                if backend.device.type == "cuda":
                    end.record()
                sync(backend.device)
                compute_ns = time.perf_counter_ns() - started
                event_ms = begin.elapsed_time(end) if backend.device.type == "cuda" else 0.0
                peak = torch.cuda.max_memory_allocated(backend.device) if backend.device.type == "cuda" else 0
                packed = pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
                row = {"step": request.step, "device": device_text, "pid": os.getpid(),
                       "compute_ns": compute_ns, "cuda_event_elapsed_ms": event_ms,
                       "peak_allocated_bytes": peak, "result_bytes": len(packed),
                       "compute_and_serialize_ns": time.perf_counter_ns() - started}
                connection.send(("result", request.step, packed, row))
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class OwnerPool:
    def __init__(self, backend, devices, threads):
        self.workers, self.cache, self.rows = [], {}, []
        self.transferred_bytes = 0
        context = mp.get_context("spawn")
        blob = pickle.dumps(backend, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            for device in devices:
                parent, child = context.Pipe()
                process = context.Process(target=worker_main, args=(child, blob, device, threads))
                process.start()
                child.close()
                self.workers.append((process, parent))
            for _, connection in self.workers:
                self.receive(connection, "ready")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(connection, expected=None):
        if not connection.poll(300):
            raise TimeoutError("Worker did not respond in 300 seconds")
        message = connection.recv()
        if message[0] == "error":
            raise RuntimeError(message[1])
        if expected is not None and message[0] != expected:
            raise RuntimeError(f"Expected {expected}, received {message[0]}")
        return message

    def start_window(self, state, view, mode, jobs):
        if self.cache or len(jobs) > len(self.workers):
            raise RuntimeError("Unconsumed result or too many owner chains")
        cpu_state, cpu_view = _cpu_transfer_snapshot(state, view)
        self.active = [connection for _, connection in self.workers[:len(jobs)]]
        self.pending = {r.step for job in jobs for r in job}
        for connection, job in zip(self.active, jobs):
            blob = pickle.dumps((cpu_state, cpu_view, mode, job), protocol=pickle.HIGHEST_PROTOCOL)
            self.transferred_bytes += len(blob)
            connection.send(("load", blob))
        for connection in self.active:
            self.receive(connection, "loaded")
        for connection in self.active:
            connection.send(("go", None))

    def get(self, step):
        if step not in self.pending:
            raise RuntimeError("Request was not scheduled or was consumed twice")
        while step not in self.cache:
            ready = wait(self.active, timeout=300)
            if not ready:
                raise TimeoutError("No worker result in 300 seconds")
            for connection in ready:
                _, found_step, payload, row = self.receive(connection, "result")
                if found_step not in self.pending or found_step in self.cache:
                    raise RuntimeError("Duplicate or unknown worker result")
                self.cache[found_step] = payload
                self.rows.append(row)
        self.pending.remove(step)
        return pickle.loads(self.cache.pop(step))

    def close(self):
        # Each request is consumed before normal close. On failure, terminate
        # only these child processes; do not block on an undrained pipe.
        for process, connection in self.workers:
            if process.is_alive():
                try:
                    connection.send(("close", None))
                except (BrokenPipeError, EOFError):
                    pass
        for process, connection in self.workers:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
            connection.close()


def execute(backend, parent, requests, query_steps, arm, pool, *, reference=None):
    service_type = OwnerVersionCache if arm == "counter" else GraphAwareDeltaCache
    service = service_type(backend, auto_publish_query_cache=False)
    is_delta = arm in {"counter", "full"}
    phases, prefixes, served = [], [], []
    counts = {"candidate": 0, "fresh_direct": 0, "invalid_fallback": 0, "built": 0}

    def measure(step, phase, fn):
        sync(backend.device)
        started = time.perf_counter_ns()
        result = fn()
        sync(backend.device)
        phases.append({"step": step, "phase": phase, "duration_ns": time.perf_counter_ns()-started})
        return result

    sync(backend.device)
    started = time.perf_counter_ns()
    state = measure(-1, "state_init", lambda: service.initial_state(parent, dataset_sha256=parent.data._e1_dataset_sha256)
                    if is_delta else backend.clone_state(parent))
    for offset in range(0, len(requests), 4):
        batch = requests[offset:offset+4]
        view = service.logical_state_view(state) if is_delta else state
        if arm == "parallel":
            jobs = measure(offset, "planning", lambda: owner_jobs(backend, view, batch))
        elif is_delta:
            plan = measure(offset, "planning", lambda: service.plan_batch(state, batch))
            jobs = [[p.request] for p in plan.requests if p.disposition is BatchDisposition.ELIGIBLE_CANDIDATE]
        else:
            jobs = []
        if jobs:
            measure(offset, "transfer_dispatch", lambda: pool.start_window(state if is_delta else None, view, arm, jobs))
            counts["built"] += sum(len(j) for j in jobs)
        for index, request in enumerate(batch):
            step = request.step
            if arm == "parallel":
                result = measure(step, "worker_wait", lambda: pool.get(step))
                state = measure(step, "commit", lambda: advance_owner(service, state, request, result))
                output = measure(step, "ensemble", lambda: backend.ensemble_output(state))
                route = "OWNER_CHAIN"
            elif is_delta:
                if plan.requests[index].disposition is BatchDisposition.DIRECT_FRESH:
                    transition = measure(step, "fresh_transition", lambda: service.apply_fresh(state, request, route=CommitRoute.FRESH_DIRECT))
                    counts["fresh_direct"] += 1
                else:
                    candidate = measure(step, "worker_wait", lambda: pool.get(step))
                    resolved = measure(step, "validation", lambda: service._resolve_candidate_context(state, request, candidate))
                    if resolved.check.verdict.value == "VALID":
                        transition = measure(step, "commit_ensemble", lambda: service._commit_candidate(state, request, candidate, resolved))
                        counts["candidate"] += 1
                    else:
                        transition = measure(step, "fresh_transition", lambda: service.apply_fresh(state, request, route=CommitRoute.FRESH_INVALID))
                        counts["invalid_fallback"] += 1
                state, output, route = transition.next_state, transition.output, transition.route.value
            else:
                transition = measure(step, "fresh_transition", lambda: backend.fresh_unlearn(state, request))
                state, output, route = transition.next_state, transition.output, "FRESH"
            groups = query_steps[step]
            materialized = measure(step, "materialize_serve", lambda: tuple(np.ascontiguousarray(output.probabilities[np.asarray(nodes,dtype=np.int64)]).copy() for nodes in groups))
            served.append((output.probabilities, materialized))
            if reference is not None:
                current = service.logical_state_view(state) if is_delta else state
                observed = {"state": backend_state_fingerprint(current), "output": probability_output_sha256(output.probabilities),
                            "queries": [probability_output_sha256(x) for x in materialized]}
                expected = reference[step] if reference else observed
                prefixes.append({"step": step, "route": route, "observed": observed, "reference": expected,
                                 "match": observed == expected})
                if observed != expected:
                    raise RuntimeError("Prefix mismatch: " + json.dumps(prefixes[-1]))
        if jobs and (pool.pending or pool.cache):
            raise RuntimeError("Window completed with unconsumed results")
        if is_delta:
            state = measure(batch[-1].step, "fold", lambda: service.fold(state))
    sync(backend.device)
    elapsed_ns = time.perf_counter_ns() - started
    # Timing passes fingerprint only after the measured loop. Audit passes
    # above exercise every prefix and are never counted as speed evidence.
    final_view = service.logical_state_view(state) if is_delta else state
    hashes = [{"output": probability_output_sha256(out), "queries": [probability_output_sha256(x) for x in groups]}
              for out, groups in served]
    return {"elapsed_ns": elapsed_ns, "phase_sum_ns": sum(r["duration_ns"] for r in phases),
            "final_state": backend_state_fingerprint(final_view), "output_hashes": hashes,
            "prefixes": prefixes, "phases": phases, **counts}
