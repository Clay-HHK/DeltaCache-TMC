"""Fixed deletion/query streams and their per-stream records."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from torch_geometric.data import Data

from deltacache.core import (
    BatchDisposition,
    CommitRoute,
    D3ForcedCandidateUnsafe,
    D3GraphBackend,
    DependencyVerdict,
    GraphAwareDeltaCache,
    compare_prediction_outputs,
    create_graph_aware_deltacache,
    create_matched_fresh_oracle,
    probability_output_sha256,
)
from deltacache.core import workloads
from deltacache.core.oracle import backend_state_fingerprint
from deltacache.state.backends.common import set_deterministic_seed
from deltacache.state.contracts import DeletionRequest
from deltacache.state.metrics import mean_jensen_shannon

from deltacache.backends.injected import (
    BackendConfig,
    CheckpointGraphEraserAdapter,
    GifAdapter,
    GraphRevokerAdapter,
    PlainGraphEraserAdapter,
)
from deltacache.workloads.phase_timing import ArmTimer


@dataclass(frozen=True)
class CellSpec:
    cell_id: str
    kind: str
    dataset: str
    workload: str
    query_delete_ratio: int
    model_seed: int
    stream_seed: int
    cluster_index: int | None = None
    timing_repeats: int = 1


@dataclass
class CellResult:
    arm_rows: list[dict[str, Any]]
    decision_rows: list[dict[str, Any]]
    storage_rows: list[dict[str, Any]]
    summary: dict[str, Any]


@dataclass(frozen=True)
class Schedule:
    targets: tuple[int, ...]
    batches: tuple[tuple[int, ...], ...]
    expected_routes: tuple[str, ...]
    schedule_digest: str
    topology_digest: str
    query_steps: tuple[tuple[tuple[int, ...], ...], ...]


def _request(cell_id: str, arm: str, repeat: int, step: int, target: int) -> DeletionRequest:
    material = f"e1-request/v1|{cell_id}|{arm}|r{repeat}|k{step}".encode("utf-8")
    return DeletionRequest(
        request_id=hashlib.sha256(material).hexdigest(), step=step, target_node=target
    )


def _extend_dataset_axis() -> None:
    expected = ("cora", "pubmed")
    current = tuple(workloads.D3_DATASETS)
    if current[:2] != expected:
        raise RuntimeError(f"unexpected vendored workload dataset axis: {current}")
    workloads.D3_DATASETS = expected + (
        "coauthor_cs",
        "coauthor_physics",
        "ogbn_arxiv",
        "synthetic_smoke",
    )


def build_schedule(spec: CellSpec, parent: object, *, deletions: int) -> Schedule:
    _extend_dataset_axis()
    stage = "formal_safety" if spec.kind == "safety" and spec.dataset != "synthetic_smoke" else "formal"
    workload = spec.workload
    generated = workloads.generate_d3_deletion_stream(
        stage=stage,
        dataset=spec.dataset,
        workload=workload,
        stream_seed=spec.stream_seed,
        train_mask=parent.data.train_mask.cpu().numpy(),
        shard_assignment=parent.shard_assignment.cpu().numpy().astype(np.int64, copy=False),
        edge_index=parent.data.edge_index,
    )
    queries = workloads.generate_d3_query_schedule(
        stage=stage,
        dataset=spec.dataset,
        workload=workload,
        query_delete_ratio=spec.query_delete_ratio,
        model_seed=spec.model_seed,
        stream_seed=spec.stream_seed,
        retained_test_nodes=parent.data.test_mask.cpu().nonzero(as_tuple=True)[0].numpy(),
    )
    targets = generated.targets[:deletions]
    return Schedule(
        targets=targets,
        batches=tuple(tuple(targets[offset : offset + 4]) for offset in range(0, deletions, 4)),
        expected_routes=generated.expected_routes[:deletions],
        schedule_digest=hashlib.sha256(np.asarray(targets, dtype="<i8").tobytes()).hexdigest(),
        topology_digest=generated.topology_digest,
        query_steps=queries.steps[:deletions],
    )


def _route(
    service: GraphAwareDeltaCache,
    state: object,
    planned: object,
    candidate: object,
) -> tuple[object, bool | None, dict[str, str]]:
    if planned.disposition is BatchDisposition.DIRECT_FRESH:
        return (
            service.apply_fresh(state, planned.request, route=CommitRoute.FRESH_DIRECT),
            None,
            {},
        )
    check, transition = service.route_candidate(state, planned.request, candidate)
    expected = {
        DependencyVerdict.VALID: CommitRoute.CANDIDATE,
        DependencyVerdict.INVALID: CommitRoute.FRESH_INVALID,
        DependencyVerdict.UNKNOWN: CommitRoute.FRESH_UNKNOWN,
    }[check.verdict]
    consistent = transition.route is expected
    detail = {} if consistent else {
        "resolver_verdict": check.verdict.value,
        "expected_commit_route": expected.value,
        "observed_commit_route": transition.route.value,
    }
    return transition, consistent, detail


def _decision_row(
    spec: CellSpec,
    *,
    row_index: int,
    event: str,
    arm: str,
    repeat: int,
    step: int,
    target_node: int,
) -> dict[str, Any]:
    return {
        "cell_id": spec.cell_id,
        "family": "e1s" if spec.kind == "safety" else "e1",
        "stage": "e1",
        "dataset": spec.dataset,
        "workload": spec.workload,
        "query_delete_ratio": spec.query_delete_ratio if spec.kind == "lifecycle" else "",
        "model_seed": spec.model_seed,
        "cluster_index": "" if spec.cluster_index is None else spec.cluster_index,
        "stream_seed": spec.stream_seed,
        "row_index": row_index,
        "event": event,
        "arm": arm,
        "repeat": repeat,
        "step": step,
        "target_node": target_node,
        "route": "",
        "source": "",
        "admission": "",
        "gold_invalid": "",
        "false_safe": "",
        "rejected": "",
        "structural_breach": "",
        "dependency_verdict": "",
        "gold_threshold": "",
        "query_batches": "",
        "query_comparators": "",
        "state_fingerprint": "",
        "output_match": "",
        "state_match": "",
        "plan_route_match": "",
        "verdict_route_consistent": "",
        "mismatch_detail": "",
        "intrinsic_json": "",
        "gold_metrics_json": "",
        "gold_invalid_by_threshold_json": "",
        "row_json": "",
    }


def _arm_row(spec: CellSpec, arm: str, repeat: int, timer: ArmTimer, fingerprint: str) -> dict[str, Any]:
    return {
        "cell_id": spec.cell_id,
        "family": "e1s" if spec.kind == "safety" else "e1",
        "stage": "e1",
        "dataset": spec.dataset,
        "workload": spec.workload,
        "query_delete_ratio": spec.query_delete_ratio if spec.kind == "lifecycle" else "",
        "model_seed": spec.model_seed,
        "cluster_index": "" if spec.cluster_index is None else spec.cluster_index,
        "stream_seed": spec.stream_seed,
        "arm": arm,
        "repeat": repeat,
        "elapsed_monotonic_ns": timer.elapsed_ns,
        "cuda_seconds": timer.cuda_seconds,
        "peak_cuda_bytes": timer.peak_bytes,
        "actual_gpu_acceleration_used": timer.device.type == "cuda",
        "final_checkpoint_generation": "",  # populated by the completed arm
        "final_backend_fingerprint": fingerprint,
    }


def _storage_row(spec: CellSpec, state: object, repeat: int) -> dict[str, Any]:
    represented = state.represented_state_object()
    model_bytes = sum(
        tensor.numel() * tensor.element_size()
        for model in state.base_state.shard_models
        for tensor in model.state_dict().values()
    )
    delta_bytes = sum(entry.delta.byte_length for entry in state.overlays)
    resident = model_bytes + delta_bytes + len(
        json.dumps(represented, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return {
        "cell_id": spec.cell_id,
        "family": "e1s" if spec.kind == "safety" else "e1",
        "stage": "e1",
        "dataset": spec.dataset,
        "workload": spec.workload,
        "query_delete_ratio": spec.query_delete_ratio if spec.kind == "lifecycle" else "",
        "model_seed": spec.model_seed,
        "cluster_index": "" if spec.cluster_index is None else spec.cluster_index,
        "stream_seed": spec.stream_seed,
        "arm": "safety-deltacache" if spec.kind == "safety" else "deltacache",
        "repeat": repeat,
        "prefix": state.base_state.step,
        "moment": "post-fourth-COMMIT-pre-fold",
        "overlay_entries": len(state.overlays),
        "transition_blobs": "",
        "wal_records": "",
        "resident_logical_bytes": resident,
        "serialized_bytes": "",
        "total_logical_bytes": "",
    }


def _run_fresh(spec: CellSpec, backend: D3GraphBackend, parent: object, schedule: Schedule, repeat: int) -> tuple[dict[str, Any], tuple[str, ...]]:
    oracle = create_matched_fresh_oracle(backend)
    state = backend.clone_state(parent)
    hashes: list[str] = []
    with ArmTimer(backend.device) as timer:
        for step, target in enumerate(schedule.targets):
            request = _request(spec.cell_id, "fresh", repeat, step, target)
            batches = tuple(np.asarray(nodes, dtype=np.int64) for nodes in schedule.query_steps[step])
            observed = oracle.one_step(state, request, query_batches=batches)
            hashes.append(probability_output_sha256(observed.output.probabilities))
            state = observed.next_state
    row = _arm_row(spec, "fresh", repeat, timer, backend_state_fingerprint(state))
    row["final_checkpoint_generation"] = len(schedule.targets) // 4
    return row, tuple(hashes)


def _run_delta(
    spec: CellSpec,
    backend: D3GraphBackend,
    parent: object,
    schedule: Schedule,
    repeat: int,
) -> tuple[
    dict[str, Any],
    tuple[str, ...],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    service = create_graph_aware_deltacache(backend)
    state = service.initial_state(parent, dataset_sha256=parent.data._e1_dataset_sha256)
    hashes: list[str] = []
    storage: list[dict[str, Any]] = []
    route_observations: list[dict[str, Any]] = []
    with ArmTimer(backend.device) as timer:
        for batch_index, targets in enumerate(schedule.batches):
            requests = tuple(
                _request(spec.cell_id, "deltacache", repeat, batch_index * 4 + i, target)
                for i, target in enumerate(targets)
            )
            plan = service.plan_batch(state, requests)
            expected = schedule.expected_routes[batch_index * 4 : batch_index * 4 + 4]
            candidates = service.build_batch_candidates(state, plan)
            for local_index, planned in enumerate(plan.requests):
                observed_plan_route = planned.disposition.value
                expected_plan_route = (
                    expected[local_index] if local_index < len(expected) else None
                )
                plan_route_match = observed_plan_route == expected_plan_route
                transition, verdict_consistent, verdict_detail = _route(
                    service,
                    state,
                    planned,
                    candidates.get(planned.index),
                )
                route_observations.append(
                    {
                        "step": planned.request.step,
                        "target_node": planned.request.target_node,
                        "observed_plan_route": observed_plan_route,
                        "expected_plan_route": expected_plan_route,
                        "plan_route_match": plan_route_match,
                        "verdict_route_consistent": verdict_consistent,
                        "verdict_route_detail": verdict_detail,
                    }
                )
                service.query_many_consume(
                    transition.next_state,
                    tuple(np.asarray(nodes, dtype=np.int64) for nodes in schedule.query_steps[planned.request.step]),
                )
                hashes.append(probability_output_sha256(transition.output.probabilities))
                state = transition.next_state
            storage.append(_storage_row(spec, state, repeat))
            state = service.fold(state)
    fingerprint = backend_state_fingerprint(service.logical_state_view(state))
    row = _arm_row(spec, "deltacache", repeat, timer, fingerprint)
    row["final_checkpoint_generation"] = state.checkpoint_generation
    return row, tuple(hashes), storage, route_observations


def run_lifecycle(spec: CellSpec, backend: D3GraphBackend, parent: object, schedule: Schedule) -> CellResult:
    arms: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    storage: list[dict[str, Any]] = []
    mismatch_counts = {
        "output_mismatch_count": 0,
        "state_mismatch_count": 0,
        "plan_route_mismatch_count": 0,
        "verdict_route_mismatch_count": 0,
        "query_output_mismatch_count": 0,
    }
    for repeat in range(spec.timing_repeats):
        fresh_row, fresh_hashes = _run_fresh(spec, backend, parent, schedule, repeat)
        delta_row, delta_hashes, moments, route_observations = _run_delta(
            spec,
            backend,
            parent,
            schedule,
            repeat,
        )
        state_match = (
            fresh_row["final_backend_fingerprint"]
            == delta_row["final_backend_fingerprint"]
        )
        if not state_match:
            mismatch_counts["state_mismatch_count"] += 1
        for step, target_node in enumerate(schedule.targets):
            fresh_hash = fresh_hashes[step] if step < len(fresh_hashes) else None
            delta_hash = delta_hashes[step] if step < len(delta_hashes) else None
            output_match = fresh_hash is not None and fresh_hash == delta_hash
            observation = (
                route_observations[step]
                if step < len(route_observations)
                else {
                    "observed_plan_route": None,
                    "expected_plan_route": schedule.expected_routes[step],
                    "plan_route_match": False,
                    "verdict_route_consistent": False,
                    "verdict_route_detail": {"error": "missing route observation"},
                }
            )
            plan_route_match = bool(observation["plan_route_match"])
            verdict_consistent = observation["verdict_route_consistent"]
            mismatch_detail: dict[str, Any] = {}
            if not output_match:
                mismatch_counts["output_mismatch_count"] += 1
                mismatch_detail["output"] = {
                    "fresh_sha256": fresh_hash,
                    "deltacache_sha256": delta_hash,
                }
            if not plan_route_match:
                mismatch_counts["plan_route_mismatch_count"] += 1
                mismatch_detail["plan_route"] = {
                    "expected": observation["expected_plan_route"],
                    "observed": observation["observed_plan_route"],
                }
            if verdict_consistent is False:
                mismatch_counts["verdict_route_mismatch_count"] += 1
                mismatch_detail["verdict_route"] = observation["verdict_route_detail"]
            final_step = step == len(schedule.targets) - 1
            if final_step and not state_match:
                mismatch_detail["state"] = {
                    "fresh_fingerprint": fresh_row["final_backend_fingerprint"],
                    "deltacache_fingerprint": delta_row["final_backend_fingerprint"],
                }
            decision = _decision_row(
                spec,
                row_index=len(decisions),
                event="EXACTNESS",
                arm="paired-deltacache-fresh",
                repeat=repeat,
                step=step,
                target_node=target_node,
            )
            decision.update(
                {
                    "route": observation["observed_plan_route"] or "",
                    "source": "matched_fresh_oracle",
                    "query_batches": len(schedule.query_steps[step]),
                    "query_comparators": "probability_output_sha256",
                    "state_fingerprint": delta_row["final_backend_fingerprint"] if final_step else "",
                    "output_match": output_match,
                    "state_match": state_match if final_step else "",
                    "plan_route_match": plan_route_match,
                    "verdict_route_consistent": (
                        "" if verdict_consistent is None else verdict_consistent
                    ),
                    "mismatch_detail": (
                        json.dumps(mismatch_detail, sort_keys=True) if mismatch_detail else ""
                    ),
                    "row_json": json.dumps(
                        {
                            "fresh_output_sha256": fresh_hash,
                            "deltacache_output_sha256": delta_hash,
                            "expected_plan_route": observation["expected_plan_route"],
                            "observed_plan_route": observation["observed_plan_route"],
                            "fresh_final_fingerprint": (
                                fresh_row["final_backend_fingerprint"] if final_step else None
                            ),
                            "deltacache_final_fingerprint": (
                                delta_row["final_backend_fingerprint"] if final_step else None
                            ),
                        },
                        sort_keys=True,
                    ),
                }
            )
            decisions.append(decision)
        arms.extend((fresh_row, delta_row))
        storage.extend(moments)
    total_mismatches = sum(mismatch_counts.values())
    return CellResult(
        arm_rows=arms,
        decision_rows=decisions,
        storage_rows=storage,
        summary={
            "status": "COMPLETE",
            "exactness_rows": len(decisions),
            **mismatch_counts,
            "mismatch_count": total_mismatches,
        },
    )


def run_safety(
    spec: CellSpec,
    backend: D3GraphBackend,
    parent: object,
    schedule: Schedule,
    thresholds: dict[str, float],
    *,
    naive_shadow: bool = False,
) -> CellResult:
    service = create_graph_aware_deltacache(backend)
    oracle = create_matched_fresh_oracle(backend)
    state = service.initial_state(parent, dataset_sha256=parent.data._e1_dataset_sha256)
    decisions: list[dict[str, Any]] = []
    storage: list[dict[str, Any]] = []
    with ArmTimer(backend.device) as timer:
        for batch_index, targets in enumerate(schedule.batches):
            requests = tuple(
                _request(spec.cell_id, "safety-deltacache", 0, batch_index * 4 + i, target)
                for i, target in enumerate(targets)
            )
            plan = service.plan_batch(state, requests)
            forced = tuple(service.build_candidate(state, request) for request in requests)
            for planned, candidate in zip(plan.requests, forced, strict=True):
                query_batches = tuple(
                    np.asarray(nodes, dtype=np.int64) for nodes in schedule.query_steps[planned.request.step]
                )
                local = oracle.one_step(state, planned.request, query_batches=query_batches)
                check = service.resolve_candidate(state, planned.request, candidate)
                try:
                    forced_output = service.forced_candidate_output(state, planned.request, candidate)
                    comparison = compare_prediction_outputs(
                        forced_output,
                        local.output,
                        expected_mask=local.output.eval_mask,
                        labels=state.base_state.data.y.cpu().numpy(),
                    )
                    jsd = max(
                        0.0,
                        mean_jensen_shannon(
                            forced_output.probabilities,
                            local.output.probabilities,
                            local.output.eval_mask,
                        ),
                    )
                    gold_invalid = bool(
                        jsd > thresholds["mean_jsd"]
                        or comparison.class_disagreement_rate > thresholds["class_disagreement_rate"]
                        or comparison.retained_accuracy_gap > thresholds["retained_accuracy_gap"]
                    )
                except D3ForcedCandidateUnsafe:
                    jsd = 1.0
                    comparison = None
                    gold_invalid = True
                transition, verdict_consistent, verdict_detail = _route(
                    service,
                    state,
                    planned,
                    candidate if planned.disposition is BatchDisposition.ELIGIBLE_CANDIDATE else None,
                )
                query_results = service.query_many_consume(transition.next_state, query_batches)
                query_output_match = (
                    len(query_results) == len(local.query_outputs)
                    and all(
                        routed.output_sha256 == fresh.output_sha256
                        for routed, fresh in zip(query_results, local.query_outputs)
                    )
                )
                admission = bool(transition.admitted)
                mismatch_detail: dict[str, Any] = {}
                if not query_output_match:
                    mismatch_detail["query_output"] = {
                        "routed_sha256": [row.output_sha256 for row in query_results],
                        "fresh_sha256": [row.output_sha256 for row in local.query_outputs],
                    }
                if verdict_consistent is False:
                    mismatch_detail["verdict_route"] = verdict_detail
                decision = _decision_row(
                    spec,
                    row_index=len(decisions),
                    event="GOLD",
                    arm="safety-deltacache",
                    repeat=0,
                    step=planned.request.step,
                    target_node=planned.request.target_node,
                )
                decision.update(
                    {
                        "route": transition.route.value,
                        "source": "matched_fresh_oracle",
                        "admission": admission,
                        "gold_invalid": gold_invalid,
                        "false_safe": admission and gold_invalid,
                        "rejected": not admission,
                        "structural_breach": admission and check.verdict is not DependencyVerdict.VALID,
                        "dependency_verdict": check.verdict.value,
                        "gold_threshold": thresholds["mean_jsd"],
                        "query_batches": len(query_batches),
                        "query_comparators": "output_sha256",
                        "state_fingerprint": backend_state_fingerprint(local.next_state),
                        "output_match": query_output_match,
                        "state_match": "",
                        "plan_route_match": "",
                        "verdict_route_consistent": (
                            "" if verdict_consistent is None else verdict_consistent
                        ),
                        "mismatch_detail": (
                            json.dumps(mismatch_detail, sort_keys=True) if mismatch_detail else ""
                        ),
                        "intrinsic_json": "",
                        "gold_metrics_json": json.dumps(
                            {
                                "mean_jsd": jsd,
                                "class_disagreement_rate": 1.0 if comparison is None else comparison.class_disagreement_rate,
                                "retained_accuracy_gap": 1.0 if comparison is None else comparison.retained_accuracy_gap,
                            },
                            sort_keys=True,
                        ),
                        "gold_invalid_by_threshold_json": "",
                        "row_json": "",
                    }
                )
                if naive_shadow:
                    decision.update(
                        {
                            "naive_would_admit": True,
                            "naive_would_be_false_safe": gold_invalid,
                        }
                    )
                decisions.append(decision)
                state = transition.next_state
            storage.append(_storage_row(spec, state, 0))
            state = service.fold(state)
    fingerprint = backend_state_fingerprint(service.logical_state_view(state))
    arm = _arm_row(spec, "safety-deltacache", 0, timer, fingerprint)
    arm["final_checkpoint_generation"] = state.checkpoint_generation
    mismatch_counts = {
        "output_mismatch_count": 0,
        "state_mismatch_count": 0,
        "plan_route_mismatch_count": 0,
        "verdict_route_mismatch_count": sum(
            row["verdict_route_consistent"] is False for row in decisions
        ),
        "query_output_mismatch_count": sum(
            row["output_match"] is False for row in decisions
        ),
    }
    summary: dict[str, Any] = {
        "status": "COMPLETE",
        "gold_rows": len(decisions),
        "admissions": sum(bool(row["admission"]) for row in decisions),
        "gold_invalid": sum(bool(row["gold_invalid"]) for row in decisions),
        "false_safe": sum(bool(row["false_safe"]) for row in decisions),
        "rejected": sum(bool(row["rejected"]) for row in decisions),
        **mismatch_counts,
        "mismatch_count": sum(mismatch_counts.values()),
    }
    if naive_shadow:
        naive_false_safe_count = sum(
            bool(row["naive_would_be_false_safe"]) for row in decisions
        )
        summary.update(
            {
                "naive_false_safe_count": naive_false_safe_count,
                "naive_false_safe_rate": (
                    naive_false_safe_count / len(decisions) if decisions else 0.0
                ),
            }
        )
    return CellResult(
        arm_rows=[arm],
        decision_rows=decisions,
        storage_rows=storage,
        summary=summary,
    )


def execute_cell(
    spec: CellSpec,
    data: Data,
    backend_settings: dict[str, Any],
    thresholds: dict[str, float],
    *,
    backend_kind: str,
    deletions: int,
    naive_shadow: bool = False,
) -> CellResult:
    random.seed(spec.model_seed)
    np.random.seed(spec.model_seed % (2**32))
    set_deterministic_seed(spec.model_seed)
    config = BackendConfig(
        dataset=spec.dataset,
        data_root="unused-dataset-injected",
        stream_id=spec.cell_id,
        seed=spec.model_seed,
        **backend_settings,
    )
    backend_class = {
        "checkpoint": CheckpointGraphEraserAdapter,
        "gif": GifAdapter,
        "graphrevoker": GraphRevokerAdapter,
        "plain": PlainGraphEraserAdapter,
    }.get(backend_kind)
    if backend_class is None:
        raise ValueError(f"unsupported backend: {backend_kind}")
    backend = backend_class(config, data)
    parent = backend.initial_state()
    schedule = build_schedule(spec, parent, deletions=deletions)
    if spec.kind == "lifecycle":
        result = run_lifecycle(spec, backend, parent, schedule)
    elif spec.kind == "safety":
        result = run_safety(
            spec,
            backend,
            parent,
            schedule,
            thresholds,
            naive_shadow=naive_shadow,
        )
    else:
        raise ValueError(f"unsupported cell kind: {spec.kind}")
    result.summary.update(
        {"schedule_digest": schedule.schedule_digest, "topology_digest": schedule.topology_digest}
    )
    return result
