#!/usr/bin/env python3
"""Shared helpers for runners: dataset checks, timing, digests, CSV/JSON output."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch_geometric
from deltacache.backends.injected import BackendConfig, PlainGraphEraserAdapter
from deltacache.workloads.graph_datasets import load_dataset
from deltacache.core import GraphAwareDeltaCache, BatchDisposition, CommitRoute
from deltacache.core.canonical import probability_output_sha256
from deltacache.core.oracle import backend_state_fingerprint
from deltacache.state.backends.grapheraser import exact_shard_data
from deltacache.state.contracts import DeletionRequest
from deltacache.execution.owner_version_cache import OwnerVersionCache

EXPECTED_DATA = {
    "cora": "eef9b9166cf37989b1eb6733b857ef54cc787fa0396750df597eec1f44d57726",
    "pubmed": "4f18c6a568d04b7e74b4031cba6b977431d340ceb067acd61a247c1a91abc68a",
}
PATTERNS = {"independent_owners": [0, 1, 2, 3, 0, 1, 2, 3],
            "interleaved_same_owner": [0, 1, 0, 1, 2, 3, 2, 3]}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sync(backend):
    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)


def timed(backend, fn):
    sync(backend)
    started = time.perf_counter_ns()
    result = fn()
    sync(backend)
    return result, time.perf_counter_ns() - started


def train_input_digest(state, target):
    """Observable owner training graph; diagnostic fingerprint, not a validator."""
    owner = int(state.shard_assignment[target])
    graph = exact_shard_data(state.data, state.shard_assignment, owner)
    h = hashlib.sha256()
    # x/y stay fixed under legal node deletions in this backend. Include them
    # nonetheless, along with the exact masked graph consumed by training.
    for name in ["x", "y", "edge_index", "train_mask"]:
        tensor = getattr(graph, name).detach().cpu().contiguous()
        h.update(name.encode() + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def requests_for(parent, scenario):
    """Node IDs selected before timing/outcome inspection; no result-based search."""
    used = {owner: 0 for owner in set(PATTERNS[scenario])}
    available = {owner: ((parent.shard_assignment == owner) & parent.data.train_mask).nonzero(as_tuple=True)[0].sort().values.tolist()
                 for owner in used}
    requests = []
    for step, owner in enumerate(PATTERNS[scenario]):
        target = available[owner][used[owner]]
        used[owner] += 1
        requests.append(DeletionRequest(f"bpilot:{scenario}:{step}:{target}", step, target))
    return requests


def run_case(backend, parent, dataset_sha, scenario, planner, out, timing_repeats):
    case_id = f"{parent.dataset}:{parent.seed}:{scenario}:{planner}"
    full = GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
    services = {"full_signature": full, "owner_version": OwnerVersionCache(backend, auto_publish_query_cache=False)}
    states = {name: service.initial_state(parent, dataset_sha256=dataset_sha) for name, service in services.items()}
    reference = backend.clone_state(parent)
    requests = requests_for(parent, scenario)
    rows, times = [], []
    audit_ns = build_ns = 0
    for start in [0, 4]:
        batch = requests[start:start+4]
        plan = full.plan_batch(states["full_signature"], batch)
        candidate_state = states["full_signature"]
        build_view = full.logical_state_view(candidate_state)
        # All requests get diagnostic candidates, including planner declines.
        # They are shared across policies, so no end-to-end speed claim follows.
        candidates = {}
        build_inputs = {}
        for index, request in enumerate(batch):
            candidate, duration = timed(backend, lambda r=request: full.build_candidate(candidate_state, r))
            candidates[index] = candidate
            build_ns += duration
            build_inputs[index] = train_input_digest(build_view, request.target_node)
        for index, request in enumerate(batch):
            eligible = plan.requests[index].disposition is BatchDisposition.ELIGIBLE_CANDIDATE
            ref_transition, duration = timed(backend, lambda: backend.fresh_unlearn(backend.clone_state(reference), request))
            audit_ns += duration
            reference = ref_transition.next_state
            ref_state_hash = backend_state_fingerprint(reference)
            ref_output_hash = probability_output_sha256(ref_transition.output.probabilities)
            current_view = full.logical_state_view(states["full_signature"])
            candidate = candidates[index]
            checks = {}
            # Warm each validator, then alternate order to avoid a fixed first call.
            for name, service in services.items():
                checks[name] = service.resolve_candidate(states[name], request, candidate)
            for repeat in range(timing_repeats):
                order = list(services) if (repeat+request.step) % 2 == 0 else list(reversed(services))
                for name in order:
                    check, elapsed = timed(backend, lambda n=name: services[n].resolve_candidate(states[n], request, candidate))
                    if check != checks[name]:
                        raise RuntimeError("Non-repeatable validator verdict")
                    times.append({"case_id": case_id, "step": request.step, "policy": name,
                                  "repeat": repeat, "validation_ns": elapsed, "verdict": check.verdict.value})
            for name, service in services.items():
                if eligible or planner == "relaxed_all":
                    check, transition = service.route_candidate(states[name], request, candidate)
                    if check != checks[name]:
                        raise RuntimeError("Route revalidation differs from measured policy")
                else:
                    transition = service.apply_fresh(states[name], request, route=CommitRoute.FRESH_DIRECT)
                states[name] = transition.next_state
                observed_state = backend_state_fingerprint(service.logical_state_view(states[name]))
                observed_output = probability_output_sha256(transition.output.probabilities)
                row = {"case_id": case_id, "dataset": parent.dataset, "model_seed": parent.seed,
                       "scenario": scenario, "planner": planner, "policy": name, "step": request.step,
                       "target": request.target_node, "owner": int(parent.shard_assignment[request.target_node]),
                       "first_owner_eligible": eligible, "diagnostic_verdict": checks[name].verdict.value,
                       "diagnostic_reason": checks[name].reason,
                       "validator_executed_in_route": eligible or planner == "relaxed_all",
                       "route": transition.route.value, "build_owner_version": build_view.shard_versions[int(parent.shard_assignment[request.target_node])],
                       "current_owner_version": current_view.shard_versions[int(parent.shard_assignment[request.target_node])],
                       "build_input_digest": build_inputs[index],
                       "current_input_digest": train_input_digest(current_view, request.target_node),
                       "candidate_bytes": len(candidate.payload),
                       "reference_state": ref_state_hash, "observed_state": observed_state,
                       "reference_output": ref_output_hash, "observed_output": observed_output,
                       "state_match": observed_state == ref_state_hash, "output_match": observed_output == ref_output_hash,
                       "policy_disagreement": checks["full_signature"].verdict != checks["owner_version"].verdict}
                rows.append(row)
                with (out / "progress.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if not row["state_match"] or not row["output_match"]:
                    raise RuntimeError(f"Prefix mismatch preserved in progress.jsonl: {case_id} step {request.step} {name}")
            print(f"STEP {case_id} {request.step} full={checks['full_signature'].verdict.value} owner={checks['owner_version'].verdict.value}", flush=True)
        states = {name: services[name].fold(state) for name, state in states.items()}
    return rows, times, {"case_id": case_id, "candidate_build_ns": build_ns, "fresh_oracle_ns": audit_ns,
                         "note": "diagnostic workload; not method end-to-end timing"}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
