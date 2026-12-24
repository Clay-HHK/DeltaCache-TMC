"""Single-window engine with separately switchable transition and prediction reuse."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import pickle
import queue
import random
import time
import traceback
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.multiprocessing as torch_mp
from torch_geometric.data import Data

from deltacache.core import (
    BatchDisposition,
    CommitRoute,
    DependencyVerdict,
    GraphAwareDeltaCache,
    probability_output_sha256,
)
from deltacache.core.adapter import D3QueryCache
from deltacache.core.oracle import backend_state_fingerprint
from deltacache.state.backends.common import set_deterministic_seed

from deltacache.execution.component_timing import PhaseRecorder
from deltacache.execution.component_support import (
    ARMS, DELTA_ARMS, AblationResult, ArmObservation, require_empty_query_cache,
)
from deltacache.backends.injected import (
    BackendConfig,
    CheckpointGraphEraserAdapter,
    GifAdapter,
    GraphRevokerAdapter,
    PlainGraphEraserAdapter,
)
from deltacache.workloads.stream_cells import CellSpec, Schedule, _arm_row, _decision_row, _request, build_schedule
from deltacache.workloads.phase_timing import ArmTimer


@dataclass(frozen=True)
class _CandidateBuildWindow:
    candidates: dict[int, object]
    build_count: int
    window_duration_ns: int
    individual_duration_ns: tuple[int, ...]
    state_transfer_duration_ns: int = 0


class _RemoteCandidateBuildError(RuntimeError):
    """A worker failed while loading one view or building one candidate."""


def _candidate_process_worker(
    command_queue: object,
    result_queue: object,
    service_payload: bytes,
    device_text: str,
) -> None:
    """Serve candidate builds in one spawn-isolated process."""

    try:
        service = pickle.loads(service_payload)
        device = torch.device(device_text)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        backend = getattr(service, "backend", None)
        if backend is not None:
            backend.device = device
        elif hasattr(service, "device"):
            service.device = device
        result_queue.put(("ready", -1, device_text))
    except BaseException as error:  # pragma: no cover - startup failures are platform-specific
        result_queue.put(
            (
                "error",
                -1,
                type(error).__name__,
                str(error),
                traceback.format_exc(),
            )
        )
        return

    state: object | None = None
    batch_view: object | None = None
    while True:
        operation, token, payload = command_queue.get()
        try:
            if operation == "close":
                result_queue.put(("closed", token))
                return
            if operation == "load":
                started_ns = time.monotonic_ns()
                state, batch_view = pickle.loads(payload)
                result_queue.put(
                    ("loaded", token, time.monotonic_ns() - started_ns)
                )
                continue
            if operation == "build":
                if state is None or batch_view is None:
                    raise RuntimeError("candidate worker has no loaded batch view")
                candidate, duration_ns = _timed_candidate_build(
                    service, state, payload, batch_view
                )
                result_queue.put(("built", token, candidate, duration_ns))
                continue
            raise ValueError(f"unknown candidate worker operation: {operation!r}")
        except BaseException as error:
            result_queue.put(
                (
                    "error",
                    token,
                    type(error).__name__,
                    str(error),
                    traceback.format_exc(),
                )
            )


@dataclass
class _CandidateProcessWorker:
    process: object
    command_queue: object
    result_queue: object


def _cpu_transfer_snapshot(state: object, batch_view: object) -> tuple[object, object]:
    """Deep-copy one batch snapshot and make every known graph tensor CPU-only."""

    snapshot_state, snapshot_view = copy.deepcopy((state, batch_view))
    graph_states = [snapshot_view]
    base_state = getattr(snapshot_state, "base_state", None)
    if base_state is not None:
        graph_states.append(base_state)
    elif hasattr(snapshot_state, "shard_models"):
        graph_states.append(snapshot_state)
    for graph_state in graph_states:
        data = getattr(graph_state, "data", None)
        if data is not None and hasattr(data, "cpu"):
            graph_state.data = data.cpu()
        models = getattr(graph_state, "shard_models", None)
        if models is not None:
            graph_state.shard_models = tuple(model.cpu() for model in models)
        assignment = getattr(graph_state, "shard_assignment", None)
        if isinstance(assignment, torch.Tensor):
            graph_state.shard_assignment = assignment.detach().cpu()
        weights = getattr(graph_state, "frozen_optimal_weights", None)
        if isinstance(weights, torch.Tensor):
            graph_state.frozen_optimal_weights = weights.detach().cpu()
    return snapshot_state, snapshot_view


class _PersistentCandidateProcessPool:
    """Dedicated spawn workers with an explicit per-window state-transfer barrier."""

    def __init__(
        self,
        service: object,
        *,
        worker_count: int,
        devices: Sequence[str],
    ) -> None:
        if worker_count < 1:
            raise ValueError("candidate process worker_count must be positive")
        if len(devices) != worker_count:
            raise ValueError("candidate process devices must match worker_count")
        self._context = torch_mp.get_context("spawn")
        self._workers: list[_CandidateProcessWorker] = []
        self._closed = False
        service_payload = pickle.dumps(service, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            for worker_index, device in enumerate(devices):
                command_queue = self._context.Queue()
                result_queue = self._context.Queue()
                process = self._context.Process(
                    target=_candidate_process_worker,
                    args=(command_queue, result_queue, service_payload, device),
                    name=f"candidate-builder-{worker_index}",
                )
                process.start()
                self._workers.append(
                    _CandidateProcessWorker(process, command_queue, result_queue)
                )
            for worker in self._workers:
                self._receive(worker, expected="ready", token=-1)
        except BaseException:
            self.close()
            raise

    def _receive(
        self,
        worker: _CandidateProcessWorker,
        *,
        expected: str,
        token: int,
    ) -> tuple[object, ...]:
        while True:
            try:
                message = worker.result_queue.get(timeout=1.0)
                break
            except queue.Empty:
                if not worker.process.is_alive():
                    raise _RemoteCandidateBuildError(
                        "candidate worker exited without returning a result"
                    )
        if message[0] == "error":
            _, remote_token, error_type, error_message, remote_traceback = message
            raise _RemoteCandidateBuildError(
                "candidate worker failed "
                f"(token={remote_token}, {error_type}: {error_message})\n"
                f"{remote_traceback}"
            )
        if message[0] != expected or message[1] != token:
            raise _RemoteCandidateBuildError(
                "candidate worker protocol mismatch: "
                f"expected ({expected!r}, {token}), got {message!r}"
            )
        return tuple(message)

    def build_window(
        self,
        state: object,
        batch_view: object,
        eligible: Sequence[object],
    ) -> tuple[tuple[tuple[object, int], ...], int, int]:
        if self._closed:
            raise RuntimeError("candidate process pool is closed")
        if not eligible:
            return (), 0, 0
        used_workers = self._workers[: min(len(self._workers), len(eligible))]
        transfer_started_ns = time.monotonic_ns()
        transfer_payload = pickle.dumps(
            _cpu_transfer_snapshot(state, batch_view),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        for worker_index, worker in enumerate(used_workers):
            worker.command_queue.put(("load", worker_index, transfer_payload))
        for worker_index, worker in enumerate(used_workers):
            self._receive(worker, expected="loaded", token=worker_index)
        state_transfer_duration_ns = time.monotonic_ns() - transfer_started_ns

        build_started_ns = time.monotonic_ns()
        assignments: list[tuple[_CandidateProcessWorker, int]] = []
        for build_index, planned in enumerate(eligible):
            worker = used_workers[build_index % len(used_workers)]
            worker.command_queue.put(("build", build_index, planned))
            assignments.append((worker, build_index))
        built: list[tuple[object, int]] = []
        for worker, build_index in assignments:
            _, _, candidate, duration_ns = self._receive(
                worker, expected="built", token=build_index
            )
            built.append((candidate, int(duration_ns)))
        build_window_duration_ns = time.monotonic_ns() - build_started_ns
        return tuple(built), state_transfer_duration_ns, build_window_duration_ns

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for worker_index, worker in enumerate(self._workers):
            if worker.process.is_alive():
                worker.command_queue.put(("close", worker_index, None))
        for worker_index, worker in enumerate(self._workers):
            if worker.process.is_alive():
                try:
                    self._receive(worker, expected="closed", token=worker_index)
                except _RemoteCandidateBuildError:
                    pass
            worker.process.join(timeout=5.0)
            if worker.process.is_alive():
                worker.process.terminate()
                worker.process.join(timeout=5.0)
            worker.command_queue.close()
            worker.result_queue.close()

    def __enter__(self) -> _PersistentCandidateProcessPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        del exc_info
        self.close()


def _timed_candidate_build(
    service: GraphAwareDeltaCache,
    state: object,
    planned: object,
    batch_view: object,
) -> tuple[object, int]:
    started_ns = time.monotonic_ns()
    candidate = service._build_candidate_from_view(
        state, planned.request, batch_view
    )
    return candidate, time.monotonic_ns() - started_ns


def _synchronize_candidate_window(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _resolve_speculative_devices(
    devices: Sequence[str] | None,
    *,
    worker_count: int,
    default_device: torch.device,
) -> tuple[str, ...]:
    if worker_count < 1:
        raise ValueError("speculative worker_count must be positive")
    requested = tuple(devices or (str(default_device),))
    if not requested:
        raise ValueError("speculative_devices must not be empty")
    if len(requested) == 1:
        requested = requested * worker_count
    elif len(requested) != worker_count:
        raise ValueError(
            "speculative_devices must contain either one device or exactly "
            f"{worker_count} devices"
        )
    return tuple(str(torch.device(device)) for device in requested)


def _validate_speculative_configuration(
    *,
    speculative_parallel_n: int,
    speculative_backend: str,
    speculative_devices: Sequence[str] | None,
    speculative_verify: bool,
) -> None:
    if speculative_parallel_n < 1:
        raise ValueError("speculative_parallel_n must be positive")
    if speculative_backend not in {"thread", "process"}:
        raise ValueError("speculative_backend must be 'thread' or 'process'")
    if speculative_devices is not None and speculative_backend != "process":
        raise ValueError("speculative_devices applies only to the process backend")
    if speculative_verify and speculative_parallel_n == 1:
        raise ValueError("speculative_verify requires speculative_parallel_n > 1")


def _verify_parallel_candidates(
    service: GraphAwareDeltaCache,
    state: object,
    eligible: Sequence[object],
    batch_view: object,
    candidates: dict[int, object],
) -> None:
    mismatches: list[dict[str, object]] = []
    for planned in eligible:
        serial_candidate, _ = _timed_candidate_build(
            service, state, planned, batch_view
        )
        parallel_candidate = candidates[planned.index]
        parallel_hash = getattr(parallel_candidate, "payload_sha256", None)
        serial_hash = getattr(serial_candidate, "payload_sha256", None)
        if not isinstance(parallel_hash, str) or not isinstance(serial_hash, str):
            raise TypeError(
                "speculative verification requires candidates with payload_sha256"
            )
        if parallel_hash != serial_hash:
            mismatches.append(
                {
                    "candidate_index": planned.index,
                    "parallel_payload_sha256": parallel_hash,
                    "serial_payload_sha256": serial_hash,
                }
            )
    if mismatches:
        raise RuntimeError(
            "speculative candidate verification failed: "
            + json.dumps(mismatches, sort_keys=True)
        )


def _build_batch_candidates(
    service: GraphAwareDeltaCache,
    state: object,
    plan: object,
    batch_view: object,
    recorder: PhaseRecorder,
    *,
    speculative_parallel_n: int,
    speculative_backend: str = "process",
    process_pool: _PersistentCandidateProcessPool | None = None,
    speculative_verify: bool = False,
) -> _CandidateBuildWindow:
    """Build one batch's eligible candidates without changing commit ordering."""

    _validate_speculative_configuration(
        speculative_parallel_n=speculative_parallel_n,
        speculative_backend=speculative_backend,
        speculative_devices=None,
        speculative_verify=speculative_verify,
    )
    eligible = tuple(
        planned
        for planned in plan.requests
        if planned.disposition is BatchDisposition.ELIGIBLE_CANDIDATE
    )
    if not eligible:
        return _CandidateBuildWindow({}, 0, 0, (), 0)

    candidates: dict[int, object] = {}
    individual_duration_ns: list[int] = []
    state_transfer_duration_ns = 0
    if speculative_parallel_n == 1:
        window_started_ns = time.monotonic_ns()
        for planned in eligible:
            with recorder.measure(planned.request.step, "candidate_build"):
                candidate, duration_ns = _timed_candidate_build(
                    service, state, planned, batch_view
                )
            candidates[planned.index] = candidate
            individual_duration_ns.append(duration_ns)
            recorder.record_host(
                planned.request.step,
                "candidate_build_individual",
                duration_ns,
            )
        window_duration_ns = time.monotonic_ns() - window_started_ns
    elif speculative_backend == "thread":
        # PhaseRecorder.measure() creates CUDA events and synchronizes the device,
        # so it is intentionally kept on the main thread and outside workers.
        _synchronize_candidate_window(recorder.device)
        window_started_ns = time.monotonic_ns()
        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=speculative_parallel_n
            ) as executor:
                futures = tuple(
                    executor.submit(
                        _timed_candidate_build,
                        service,
                        state,
                        planned,
                        batch_view,
                    )
                    for planned in eligible
                )
                built = tuple(future.result() for future in futures)
        finally:
            _synchronize_candidate_window(recorder.device)
        window_duration_ns = time.monotonic_ns() - window_started_ns
        recorder.record_host(
            eligible[0].request.step,
            "candidate_build",
            window_duration_ns,
        )
        for planned, (candidate, duration_ns) in zip(eligible, built, strict=True):
            candidates[planned.index] = candidate
            individual_duration_ns.append(duration_ns)
            recorder.record_host(
                planned.request.step,
                "candidate_build_individual",
                duration_ns,
            )
    else:
        if process_pool is None:
            raise ValueError("process speculative builds require a persistent pool")
        built, state_transfer_duration_ns, window_duration_ns = process_pool.build_window(
            state, batch_view, eligible
        )
        recorder.record_host(
            eligible[0].request.step,
            "state_transfer",
            state_transfer_duration_ns,
        )
        recorder.record_host(
            eligible[0].request.step,
            "candidate_build",
            window_duration_ns,
        )
        for planned, (candidate, duration_ns) in zip(eligible, built, strict=True):
            candidates[planned.index] = candidate
            individual_duration_ns.append(duration_ns)
            recorder.record_host(
                planned.request.step,
                "candidate_build_individual",
                duration_ns,
            )

    if speculative_verify and speculative_parallel_n > 1:
        _verify_parallel_candidates(
            service, state, eligible, batch_view, candidates
        )

    return _CandidateBuildWindow(
        candidates=candidates,
        build_count=len(eligible),
        window_duration_ns=window_duration_ns,
        individual_duration_ns=tuple(individual_duration_ns),
        state_transfer_duration_ns=state_transfer_duration_ns,
    )


def _e5_row(row: dict[str, Any], spec: CellSpec) -> dict[str, Any]:
    row.update({"family": "e5", "stage": "e5", "query_delete_ratio": spec.query_delete_ratio})
    return row


def _slice_hashes(full: np.ndarray, groups: Sequence[np.ndarray]) -> tuple[str, ...]:
    return tuple(
        probability_output_sha256(
            np.ascontiguousarray(full[nodes]), expected_rows=32
        )
        for nodes in groups
    )


def _recompute_hashes(backend: object, state: object, groups: Sequence[np.ndarray]) -> tuple[str, ...]:
    hashes: list[str] = []
    for nodes in groups:
        # ``ensemble_output`` is a read-only functional evaluation.  A full
        # state deepcopy here copied all shard checkpoints and graph tensors
        # once per query group, even though the no-query-reuse arm only
        # requires an independent full ensemble *evaluation*.  Keep every
        # ensemble evaluation and reuse only the already-trained immutable
        # shard state; no probability output is cached across groups.
        output = backend.ensemble_output(state)
        hashes.extend(_slice_hashes(output.probabilities, (nodes,)))
    return tuple(hashes)


def _run_fresh_arm(
    spec: CellSpec,
    backend: object,
    parent: object,
    schedule: Schedule,
    requests: tuple[object, ...],
    repeat: int,
    arm: str,
) -> ArmObservation:
    state = backend.clone_state(parent)
    recorder = PhaseRecorder(spec, arm, repeat, backend.device)
    transition_hashes: list[str] = []
    query_hashes: list[tuple[str, ...]] = []
    with ArmTimer(backend.device) as timer:
        for step, request in enumerate(requests):
            groups = tuple(
                np.asarray(nodes, dtype=np.int64) for nodes in schedule.query_steps[step]
            )
            with recorder.measure(step, "transition"):
                transition = backend.fresh_unlearn(backend.clone_state(state), request)
                state = transition.next_state
            transition_hashes.append(
                probability_output_sha256(transition.output.probabilities)
            )
            if arm == "fresh_naive":
                with recorder.measure(step, "query_serving"):
                    query_hashes.append(_recompute_hashes(backend, state, groups))
                continue
            with recorder.measure(step, "materialization"):
                materialized = np.ascontiguousarray(
                    transition.output.probabilities
                ).copy()
            if arm == "query_reuse_only":
                cache = D3QueryCache()
                with recorder.measure(step, "validation"):
                    state_root = backend_state_fingerprint(state)
                    cache.store(state_root, materialized)
                    cached = cache.consume(
                        state_root, expected_rows=int(state.data.num_nodes)
                    )
                    if cached is None:
                        raise RuntimeError("query reuse cache lost its materialization")
                    materialized = cached
                    require_empty_query_cache(cache, "query_reuse_only consume")
            with recorder.measure(step, "query_serving"):
                query_hashes.append(_slice_hashes(materialized, groups))
    recorder.close(timer.elapsed_ns, timer.cuda_seconds, residual_step=len(schedule.targets) - 1)
    row = _e5_row(
        _arm_row(spec, arm, repeat, timer, backend_state_fingerprint(state)), spec
    )
    row["final_checkpoint_generation"] = len(schedule.targets) // 4
    empty_routes = tuple({} for _ in schedule.targets)
    return ArmObservation(
        row, tuple(transition_hashes), tuple(query_hashes), empty_routes, recorder.rows
    )


def _route_delta(
    service: GraphAwareDeltaCache,
    state: object,
    planned: object,
    candidate: object,
    recorder: PhaseRecorder,
) -> tuple[object, bool | None, str]:
    step = int(planned.request.step)
    if planned.disposition is BatchDisposition.DIRECT_FRESH:
        with recorder.measure(step, "transition"):
            transition = service.apply_fresh(
                state, planned.request, route=CommitRoute.FRESH_DIRECT
            )
        return transition, None, ""
    with recorder.measure(step, "validation"):
        resolved = service._resolve_candidate_context(state, planned.request, candidate)
    expected_route = {
        DependencyVerdict.VALID: CommitRoute.CANDIDATE,
        DependencyVerdict.INVALID: CommitRoute.FRESH_INVALID,
        DependencyVerdict.UNKNOWN: CommitRoute.FRESH_UNKNOWN,
    }[resolved.check.verdict]
    with recorder.measure(step, "transition"):
        if resolved.check.verdict is DependencyVerdict.VALID:
            transition = service._commit_candidate(
                state, planned.request, candidate, resolved
            )
        else:
            transition = service.apply_fresh(
                state, planned.request, route=expected_route
            )
    return transition, transition.route is expected_route, resolved.check.verdict.value


def _run_delta_arm(
    spec: CellSpec,
    backend: object,
    parent: object,
    schedule: Schedule,
    requests: tuple[object, ...],
    repeat: int,
    arm: str,
    *,
    speculative_parallel_n: int = 1,
    speculative_backend: str = "process",
    speculative_devices: Sequence[str] | None = None,
    speculative_verify: bool = False,
) -> ArmObservation:
    _validate_speculative_configuration(
        speculative_parallel_n=speculative_parallel_n,
        speculative_backend=speculative_backend,
        speculative_devices=speculative_devices,
        speculative_verify=speculative_verify,
    )
    service = GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
    state = service.initial_state(parent, dataset_sha256=parent.data._e1_dataset_sha256)
    recorder = PhaseRecorder(spec, arm, repeat, backend.device)
    transition_hashes: list[str] = []
    query_hashes: list[tuple[str, ...]] = []
    routes: list[dict[str, Any]] = []
    build_windows: list[_CandidateBuildWindow] = []
    process_pool: _PersistentCandidateProcessPool | None = None
    if speculative_parallel_n > 1 and speculative_backend == "process":
        worker_devices = _resolve_speculative_devices(
            speculative_devices,
            worker_count=speculative_parallel_n,
            default_device=backend.device,
        )
        process_pool = _PersistentCandidateProcessPool(
            service,
            worker_count=speculative_parallel_n,
            devices=worker_devices,
        )
    try:
        with ArmTimer(backend.device) as timer:
            for batch_start in range(0, len(requests), 4):
                batch_requests = requests[batch_start : batch_start + 4]
                plan = service.plan_batch(state, batch_requests)
                batch_view = service.logical_state_view(state)
                build_window = _build_batch_candidates(
                    service,
                    state,
                    plan,
                    batch_view,
                    recorder,
                    speculative_parallel_n=speculative_parallel_n,
                    speculative_backend=speculative_backend,
                    process_pool=process_pool,
                    speculative_verify=speculative_verify,
                )
                build_windows.append(build_window)
                candidates = build_window.candidates
                expected = schedule.expected_routes[batch_start : batch_start + 4]
                for local_index, planned in enumerate(plan.requests):
                    transition, verdict_consistent, verdict = _route_delta(
                        service,
                        state,
                        planned,
                        candidates.get(planned.index),
                        recorder,
                    )
                    state = transition.next_state
                    step = int(planned.request.step)
                    if arm == "delta_transition_only":
                        require_empty_query_cache(state.query_cache, arm)
                    groups = tuple(
                        np.asarray(nodes, dtype=np.int64)
                        for nodes in schedule.query_steps[step]
                    )
                    transition_hashes.append(
                        probability_output_sha256(transition.output.probabilities)
                    )
                    if arm == "full_deltacache":
                        with recorder.measure(step, "materialization"):
                            materialized = np.ascontiguousarray(
                                transition.output.probabilities
                            ).copy()
                        with recorder.measure(step, "validation"):
                            state.query_cache.store(state.state_root, materialized)
                        with recorder.measure(step, "query_serving"):
                            results = service.query_many_consume(state, groups)
                            query_hashes.append(
                                tuple(row.output_sha256 for row in results)
                            )
                            require_empty_query_cache(
                                state.query_cache, "full_deltacache consume"
                            )
                    else:
                        with recorder.measure(step, "query_serving"):
                            logical = service.logical_state_view(state)
                            query_hashes.append(
                                _recompute_hashes(backend, logical, groups)
                            )
                    observed = planned.disposition.value
                    expected_route = expected[local_index]
                    routes.append(
                        {
                            "observed_plan_route": observed,
                            "expected_plan_route": expected_route,
                            "plan_route_match": observed == expected_route,
                            "verdict_route_consistent": verdict_consistent,
                            "dependency_verdict": verdict,
                            "commit_route": transition.route.value,
                        }
                    )
                with recorder.measure(plan.requests[-1].request.step, "fold"):
                    state = service.fold(state)
    finally:
        if process_pool is not None:
            process_pool.close()
    recorder.close(timer.elapsed_ns, timer.cuda_seconds, residual_step=len(schedule.targets) - 1)
    fingerprint = backend_state_fingerprint(service.logical_state_view(state))
    row = _e5_row(_arm_row(spec, arm, repeat, timer, fingerprint), spec)
    row["final_checkpoint_generation"] = state.checkpoint_generation
    total_window_ns = sum(window.window_duration_ns for window in build_windows)
    total_individual_ns = sum(
        sum(window.individual_duration_ns) for window in build_windows
    )
    row.update(
        {
            "builds_per_window_mean": (
                sum(window.build_count for window in build_windows) / len(build_windows)
                if build_windows
                else 0.0
            ),
            "speculative_parallel_n": speculative_parallel_n,
            "build_overlap_ratio": (
                total_individual_ns / total_window_ns if total_window_ns else ""
            ),
        }
    )
    return ArmObservation(
        row, tuple(transition_hashes), tuple(query_hashes), tuple(routes), recorder.rows
    )


def run_ablation(
    spec: CellSpec,
    backend: object,
    parent: object,
    schedule: Schedule,
    *,
    speculative_parallel_n: int = 1,
    speculative_backend: str = "process",
    speculative_devices: Sequence[str] | None = None,
    speculative_verify: bool = False,
) -> AblationResult:
    _validate_speculative_configuration(
        speculative_parallel_n=speculative_parallel_n,
        speculative_backend=speculative_backend,
        speculative_devices=speculative_devices,
        speculative_verify=speculative_verify,
    )
    arms: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    phases: list[dict[str, Any]] = []
    mismatch_counts = {
        "output_mismatch_count": 0,
        "state_mismatch_count": 0,
        "plan_route_mismatch_count": 0,
        "verdict_route_mismatch_count": 0,
        "query_output_mismatch_count": 0,
    }
    for repeat in range(spec.timing_repeats):
        requests = tuple(
            _request(spec.cell_id, "e5-shared", repeat, step, target)
            for step, target in enumerate(schedule.targets)
        )
        observations: dict[str, ArmObservation] = {}
        for arm in ARMS:
            print(
                f"ARM START cell={spec.cell_id} repeat={repeat} arm={arm}",
                flush=True,
            )
            if arm in DELTA_ARMS:
                observed = _run_delta_arm(
                    spec,
                    backend,
                    parent,
                    schedule,
                    requests,
                    repeat,
                    arm,
                    speculative_parallel_n=speculative_parallel_n,
                    speculative_backend=speculative_backend,
                    speculative_devices=speculative_devices,
                    speculative_verify=speculative_verify,
                )
            else:
                observed = _run_fresh_arm(
                    spec, backend, parent, schedule, requests, repeat, arm
                )
                observed.row.update(
                    {
                        "builds_per_window_mean": 0.0,
                        "speculative_parallel_n": speculative_parallel_n,
                        "build_overlap_ratio": "",
                    }
                )
            elapsed_seconds = int(observed.row["elapsed_monotonic_ns"]) / 1_000_000_000.0
            print(
                f"ARM COMPLETE cell={spec.cell_id} repeat={repeat} arm={arm} "
                f"elapsed_seconds={elapsed_seconds:.6f}",
                flush=True,
            )
            observations[arm] = observed
            arms.append(observed.row)
            phases.extend(observed.phases)
        reference = observations["fresh_naive"]
        for arm in ARMS:
            observed = observations[arm]
            state_match = (
                observed.row["final_backend_fingerprint"]
                == reference.row["final_backend_fingerprint"]
            )
            if not state_match:
                mismatch_counts["state_mismatch_count"] += 1
            for step, target in enumerate(schedule.targets):
                output_match = (
                    observed.transition_hashes[step]
                    == reference.transition_hashes[step]
                )
                query_match = observed.query_hashes[step] == reference.query_hashes[step]
                route = observed.route_rows[step]
                plan_match = route.get("plan_route_match")
                verdict_match = route.get("verdict_route_consistent")
                if not output_match:
                    mismatch_counts["output_mismatch_count"] += 1
                if not query_match:
                    mismatch_counts["query_output_mismatch_count"] += 1
                if plan_match is False:
                    mismatch_counts["plan_route_mismatch_count"] += 1
                if verdict_match is False:
                    mismatch_counts["verdict_route_mismatch_count"] += 1
                final = step == len(schedule.targets) - 1
                detail = {}
                if not output_match:
                    detail["transition_output"] = {
                        "fresh_naive": reference.transition_hashes[step],
                        arm: observed.transition_hashes[step],
                    }
                if not query_match:
                    detail["query_outputs"] = {
                        "fresh_naive": reference.query_hashes[step],
                        arm: observed.query_hashes[step],
                    }
                if final and not state_match:
                    detail["final_state"] = {
                        "fresh_naive": reference.row["final_backend_fingerprint"],
                        arm: observed.row["final_backend_fingerprint"],
                    }
                decision = _e5_row(
                    _decision_row(
                        spec,
                        row_index=len(decisions),
                        event="ABLATION_EQUIVALENCE",
                        arm=arm,
                        repeat=repeat,
                        step=step,
                        target_node=target,
                    ),
                    spec,
                )
                decision.update(
                    {
                        "route": route.get("commit_route", ""),
                        "source": "fresh_naive_reference",
                        "dependency_verdict": route.get("dependency_verdict", ""),
                        "query_batches": len(schedule.query_steps[step]),
                        "query_comparators": "probability_output_sha256",
                        "state_fingerprint": (
                            observed.row["final_backend_fingerprint"] if final else ""
                        ),
                        "output_match": output_match,
                        "state_match": state_match if final else "",
                        "plan_route_match": "" if plan_match is None else plan_match,
                        "verdict_route_consistent": (
                            "" if verdict_match is None else verdict_match
                        ),
                        "mismatch_detail": (
                            json.dumps(detail, sort_keys=True) if detail else ""
                        ),
                        "row_json": json.dumps(
                            {
                                "query_outputs_match": query_match,
                                "reference_arm": "fresh_naive",
                                "schedule_digest": schedule.schedule_digest,
                                "transition_output_match": output_match,
                            },
                            sort_keys=True,
                        ),
                    }
                )
                decisions.append(decision)
    return AblationResult(
        arm_rows=arms,
        decision_rows=decisions,
        storage_rows=[],
        phase_rows=phases,
        summary={
            "status": "COMPLETE",
            "exactness_rows": len(decisions),
            "arm_schedule_digests": {arm: schedule.schedule_digest for arm in ARMS},
            **mismatch_counts,
            "mismatch_count": sum(mismatch_counts.values()),
        },
    )


def execute_ablation_cell(
    spec: CellSpec,
    data: Data,
    backend_settings: dict[str, Any],
    *,
    backend_kind: str,
    deletions: int,
    speculative_parallel_n: int = 1,
    speculative_backend: str = "process",
    speculative_devices: Sequence[str] | None = None,
    speculative_verify: bool = False,
) -> AblationResult:
    _validate_speculative_configuration(
        speculative_parallel_n=speculative_parallel_n,
        speculative_backend=speculative_backend,
        speculative_devices=speculative_devices,
        speculative_verify=speculative_verify,
    )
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
    result = run_ablation(
        spec,
        backend,
        parent,
        schedule,
        speculative_parallel_n=speculative_parallel_n,
        speculative_backend=speculative_backend,
        speculative_devices=speculative_devices,
        speculative_verify=speculative_verify,
    )
    result.summary.update(
        {
            "schedule_digest": schedule.schedule_digest,
            "topology_digest": schedule.topology_digest,
        }
    )
    return result
