"""E2c contracts for the GraphSAGE checkpoint model-axis spot check."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from deltacache.core import (
    CommitRoute,
    D3CheckpointGraphEraserAdapter,
    D3CheckpointGraphEraserConfig,
    DependencyVerdict,
    GraphAwareDeltaCache,
    decode_parameter_delta,
)
from deltacache.core.backend import (
    D3_BACKEND_NAME,
    D3_BACKEND_VERSION,
)
from deltacache.core.capabilities import (
    D3_CHECKPOINT_BACKEND,
    D3_CHECKPOINT_SAGE_BACKEND,
)
from deltacache.core.canonical import (
    D3DeltaHeader,
    affected_digest,
    compose_parameter_delta,
    model_fingerprint,
    parameter_delta_from_models,
    tensor_layout_digest,
)
from deltacache.state.backends.common import new_model
from deltacache.state.backends.grapheraser import (
    EMPTY_SHARD_HISTORY_DIGEST,
    GraphEraserState,
)
from deltacache.state.contracts import DeletionRequest


def _data() -> Data:
    generator = torch.Generator().manual_seed(1217)
    node_count = 72
    source: list[int] = []
    target: list[int] = []
    for node in range(node_count - 1):
        source.extend((node, node + 1))
        target.extend((node + 1, node))
    return Data(
        x=torch.randn((node_count, 3), generator=generator, dtype=torch.float32),
        y=torch.tensor([node % 2 for node in range(node_count)], dtype=torch.int64),
        edge_index=torch.tensor([source, target], dtype=torch.int64),
        train_mask=torch.tensor([True] * 40 + [False] * 32),
        val_mask=torch.zeros(node_count, dtype=torch.bool),
        test_mask=torch.tensor([False] * 40 + [True] * 32),
    )


def _config(tmp_path: Path, model_arch: str = "gcn") -> D3CheckpointGraphEraserConfig:
    return D3CheckpointGraphEraserConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id=f"e2c-{model_arch}-unit",
        seed=24601,
        device="cpu",
        model_arch=model_arch,
    )


def _state(
    adapter: D3CheckpointGraphEraserAdapter,
    *,
    model_arch: str,
) -> GraphEraserState:
    data = _data()
    assignment = adapter._partition(data)
    models: list[torch.nn.Module] = []
    for shard_id in range(20):
        torch.manual_seed(3100 + shard_id)
        models.append(
            new_model(
                data,
                64,
                dropout=0.5,
                model_arch=model_arch,
            )
        )
    return GraphEraserState(
        dataset="cora",
        stream_id="e2c-unit",
        data=data,
        shard_models=tuple(models),
        shard_assignment=assignment,
        shard_versions=tuple(0 for _ in range(20)),
        step=0,
        graph_version=0,
        model_version=0,
        deleted_nodes=(),
        seed=adapter.config.seed,
        shard_history_digests=tuple(
            EMPTY_SHARD_HISTORY_DIGEST for _ in range(20)
        ),
        shard_local_sequences=tuple(0 for _ in range(20)),
    )


def _parameter_bytes(models: Iterable[torch.nn.Module]) -> tuple[bytes, ...]:
    return tuple(
        b"".join(
            tensor.detach().cpu().contiguous().numpy().tobytes(order="C")
            for _, tensor in sorted(model.state_dict().items())
        )
        for model in models
    )


def _request() -> DeletionRequest:
    return DeletionRequest(request_id="e2c-r00", step=0, target_node=0)


def test_sage_smoke_graph_candidate_and_fresh_are_byte_exact(tmp_path: Path) -> None:
    backend = D3CheckpointGraphEraserAdapter(_config(tmp_path, "sage"))
    service = GraphAwareDeltaCache(backend)
    state = service.initial_state(
        _state(backend, model_arch="sage"),
        dataset_sha256="7" * 64,
    )
    request = _request()

    candidate = service.build_candidate(state, request)
    candidate_transition = service.apply_candidate(state, request, candidate)
    fresh_transition = service.apply_fresh(
        state.clone(),
        request,
        route=CommitRoute.FRESH_ORACLE,
    )

    header = decode_parameter_delta(candidate).header
    assert header.backend == D3_CHECKPOINT_SAGE_BACKEND.name
    assert header.backend_version == D3_CHECKPOINT_SAGE_BACKEND.version
    assert header.config_digest == D3_CHECKPOINT_SAGE_BACKEND.config_digest
    assert candidate_transition.transition_delta.payload == fresh_transition.transition_delta.payload
    assert (
        candidate_transition.output.probabilities.tobytes()
        == fresh_transition.output.probabilities.tobytes()
    )
    assert (
        candidate_transition.output.parameters.tobytes()
        == fresh_transition.output.parameters.tobytes()
    )
    assert (
        candidate_transition.output.eval_mask.tobytes()
        == fresh_transition.output.eval_mask.tobytes()
    )
    assert candidate_transition.output.accuracy == fresh_transition.output.accuracy
    candidate_models = candidate_transition.next_state.materialize_backend_state().shard_models
    fresh_models = fresh_transition.next_state.materialize_backend_state().shard_models
    assert _parameter_bytes(candidate_models) == _parameter_bytes(fresh_models)


def test_gcn_and_sage_artifacts_are_rejected_both_directions(tmp_path: Path) -> None:
    gcn = D3CheckpointGraphEraserAdapter(_config(tmp_path, "gcn"))
    sage = D3CheckpointGraphEraserAdapter(_config(tmp_path, "sage"))
    gcn_service = GraphAwareDeltaCache(gcn)
    sage_service = GraphAwareDeltaCache(sage)
    gcn_state = gcn_service.initial_state(
        _state(gcn, model_arch="gcn"),
        dataset_sha256="8" * 64,
    )
    sage_state = sage_service.initial_state(
        _state(sage, model_arch="sage"),
        dataset_sha256="8" * 64,
    )
    request = _request()

    gcn_candidate = gcn_service.build_candidate(gcn_state, request)
    sage_candidate = sage_service.build_candidate(sage_state, request)
    rejected_by_gcn = gcn_service.resolve_candidate(gcn_state, request, sage_candidate)
    rejected_by_sage = sage_service.resolve_candidate(sage_state, request, gcn_candidate)

    assert rejected_by_gcn.verdict is DependencyVerdict.INVALID
    assert rejected_by_gcn.reason == "backend version mismatch"
    assert rejected_by_sage.verdict is DependencyVerdict.INVALID
    assert rejected_by_sage.reason == "backend version mismatch"


def test_sage_parameter_delta_round_trip_is_byte_exact() -> None:
    data = _data()
    torch.manual_seed(4321)
    base = new_model(data, 8, dropout=0.5, model_arch="sage").cpu()
    successor = copy.deepcopy(base)
    with torch.no_grad():
        for index, parameter in enumerate(successor.parameters(), start=1):
            parameter.add_(index / 128.0)
    header = D3DeltaHeader(
        backend=D3_CHECKPOINT_SAGE_BACKEND.name,
        backend_version=D3_CHECKPOINT_SAGE_BACKEND.version,
        config_digest=D3_CHECKPOINT_SAGE_BACKEND.config_digest,
        partition_digest="9" * 64,
        owner_shard=0,
        owner_version=0,
        owner_history_digest=EMPTY_SHARD_HISTORY_DIGEST,
        base_model_fingerprint=model_fingerprint(base),
        layout_digest=tensor_layout_digest(base.state_dict()),
        target_node=0,
        affected_digest=affected_digest((0, 1)),
        build_step=0,
    )

    delta = parameter_delta_from_models(base, successor, header)
    decoded = decode_parameter_delta(delta)
    composed = compose_parameter_delta(base, delta)
    reencoded = parameter_delta_from_models(base, composed, header)

    assert tuple(decoded.tensors) == tuple(sorted(base.state_dict()))
    assert _parameter_bytes((composed,)) == _parameter_bytes((successor,))
    assert reencoded.payload == delta.payload
    assert reencoded.payload_sha256 == delta.payload_sha256


def test_default_arch_preserves_frozen_gcn_identity(tmp_path: Path) -> None:
    implicit = D3CheckpointGraphEraserConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id="e2c-default-unit",
        seed=24601,
        device="cpu",
    )
    explicit = _config(tmp_path, "gcn")
    implicit_backend = D3CheckpointGraphEraserAdapter(implicit)
    explicit_backend = D3CheckpointGraphEraserAdapter(explicit)

    assert implicit.model_arch == "gcn"
    assert D3_BACKEND_NAME == "checkpoint_grapheraser_d3_fixed_partition"
    assert D3_BACKEND_VERSION == (
        "fixed-split2024-fixed-partition2024-warm-start-grapheraser-e20-v1"
    )
    assert implicit_backend.d3_backend_name == D3_CHECKPOINT_BACKEND.name
    assert implicit_backend.d3_backend_version == D3_CHECKPOINT_BACKEND.version
    assert implicit_backend.d3_config_digest == D3_CHECKPOINT_BACKEND.config_digest
    assert (
        implicit_backend.d3_backend_name,
        implicit_backend.d3_backend_version,
        implicit_backend.d3_config_digest,
    ) == (
        explicit_backend.d3_backend_name,
        explicit_backend.d3_backend_version,
        explicit_backend.d3_config_digest,
    )
