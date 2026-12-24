"""E2a contracts for the cold-retrain plain GraphEraser D3 backend."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from deltacache.core import (
    CommitRoute,
    D3CheckpointGraphEraserAdapter,
    D3CheckpointGraphEraserConfig,
    D3PlainGraphEraserAdapter,
    D3PlainGraphEraserConfig,
    DependencyVerdict,
    GraphAwareDeltaCache,
    create_matched_fresh_oracle,
    decode_parameter_delta,
)
from deltacache.core.canonical import (
    compose_parameter_delta,
    parameter_delta_from_models,
)
from deltacache.state.backends.common import new_model
from deltacache.state.backends.grapheraser import (
    EMPTY_SHARD_HISTORY_DIGEST,
    GraphEraserState,
)
from deltacache.state.contracts import DeletionRequest


def _data() -> Data:
    generator = torch.Generator().manual_seed(71)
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


def _plain_config(tmp_path, *, seed: int = 17321) -> D3PlainGraphEraserConfig:
    return D3PlainGraphEraserConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id="e2a-plain-unit",
        seed=seed,
        device="cpu",
    )


def _checkpoint_config(tmp_path, *, seed: int = 17321) -> D3CheckpointGraphEraserConfig:
    return D3CheckpointGraphEraserConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id="e2a-checkpoint-unit",
        seed=seed,
        device="cpu",
    )


def _state(adapter: D3PlainGraphEraserAdapter | D3CheckpointGraphEraserAdapter) -> GraphEraserState:
    data = _data()
    assignment = adapter._partition(data)
    models: list[torch.nn.Module] = []
    for shard_id in range(20):
        torch.manual_seed(900 + shard_id)
        models.append(new_model(data, 64, dropout=0.5))
    return GraphEraserState(
        dataset="cora",
        stream_id="e2a-unit",
        data=data,
        shard_models=tuple(models),
        shard_assignment=assignment,
        shard_versions=tuple(0 for _ in range(20)),
        step=0,
        graph_version=0,
        model_version=0,
        deleted_nodes=(),
        seed=adapter.config.seed,
        shard_history_digests=tuple(EMPTY_SHARD_HISTORY_DIGEST for _ in range(20)),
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
    return DeletionRequest(request_id="e2a-r00", step=0, target_node=0)


def test_plain_clone_is_independent(tmp_path) -> None:
    adapter = D3PlainGraphEraserAdapter(_plain_config(tmp_path))
    state = _state(adapter)
    original_x = state.data.x.clone()
    original_assignment = state.shard_assignment.clone()
    original_models = _parameter_bytes(state.shard_models)

    cloned = adapter.clone_state(state)
    cloned.data.x[0, 0] += 7.0
    cloned.shard_assignment[0] = -1
    with torch.no_grad():
        next(iter(cloned.shard_models[0].parameters())).reshape(-1)[0].add_(1.0)

    torch.testing.assert_close(state.data.x, original_x, rtol=0, atol=0)
    torch.testing.assert_close(state.shard_assignment, original_assignment, rtol=0, atol=0)
    assert _parameter_bytes(state.shard_models) == original_models


def test_plain_fixed_partition_is_seed_independent(tmp_path) -> None:
    data = _data()
    first = D3PlainGraphEraserAdapter(_plain_config(tmp_path, seed=11))
    second = D3PlainGraphEraserAdapter(_plain_config(tmp_path, seed=99999))

    first_assignment = first._partition(data)
    second_assignment = second._partition(data)

    torch.testing.assert_close(first_assignment, second_assignment, rtol=0, atol=0)
    assert set(first_assignment[data.train_mask].tolist()) == set(range(20))
    assert torch.equal(
        first_assignment[data.test_mask],
        torch.full((32,), -1, dtype=torch.int64),
    )


def test_plain_candidate_and_fresh_are_byte_exact(tmp_path) -> None:
    backend = D3PlainGraphEraserAdapter(_plain_config(tmp_path))
    service = GraphAwareDeltaCache(backend)
    parent = _state(backend)
    state = service.initial_state(parent, dataset_sha256="a" * 64)
    request = _request()

    candidate = service.build_candidate(state, request)
    candidate_transition = service.apply_candidate(state, request, candidate)
    fresh_transition = service.apply_fresh(
        state.clone(),
        request,
        route=CommitRoute.FRESH_ORACLE,
    )

    header = decode_parameter_delta(candidate).header
    assert header.backend == backend.d3_backend_name
    assert header.backend_version == backend.d3_backend_version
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
    candidate_state = candidate_transition.next_state.materialize_backend_state()
    fresh_state = fresh_transition.next_state.materialize_backend_state()
    assert _parameter_bytes(candidate_state.shard_models) == _parameter_bytes(
        fresh_state.shard_models
    )


def test_cross_backend_candidates_are_rejected_both_directions(tmp_path) -> None:
    checkpoint = D3CheckpointGraphEraserAdapter(_checkpoint_config(tmp_path))
    plain = D3PlainGraphEraserAdapter(_plain_config(tmp_path))
    parent = _state(plain)
    checkpoint_service = GraphAwareDeltaCache(checkpoint)
    plain_service = GraphAwareDeltaCache(plain)
    checkpoint_state = checkpoint_service.initial_state(parent, dataset_sha256="b" * 64)
    plain_state = plain_service.initial_state(parent, dataset_sha256="b" * 64)
    request = _request()

    checkpoint_candidate = checkpoint_service.build_candidate(checkpoint_state, request)
    plain_candidate = plain_service.build_candidate(plain_state, request)
    rejected_by_plain = plain_service.resolve_candidate(
        plain_state,
        request,
        checkpoint_candidate,
    )
    rejected_by_checkpoint = checkpoint_service.resolve_candidate(
        checkpoint_state,
        request,
        plain_candidate,
    )

    assert rejected_by_plain.verdict is DependencyVerdict.INVALID
    assert rejected_by_plain.reason == "backend identity mismatch"
    assert rejected_by_checkpoint.verdict is DependencyVerdict.INVALID
    assert rejected_by_checkpoint.reason == "backend identity mismatch"
    with pytest.raises(RuntimeError, match="oracle state backend identity mismatch"):
        create_matched_fresh_oracle(plain).one_step(checkpoint_state, request)


def test_unknown_backend_identity_fails_closed(tmp_path) -> None:
    class UnknownIdentityBackend(D3PlainGraphEraserAdapter):
        d3_backend_name = "unknown-d3-backend"
        d3_backend_version = "unknown-v1"

    backend = UnknownIdentityBackend(_plain_config(tmp_path))
    with pytest.raises(ValueError, match="unsupported D3 backend identity"):
        GraphAwareDeltaCache(backend)

    plain = D3PlainGraphEraserAdapter(_plain_config(tmp_path))
    service = GraphAwareDeltaCache(plain)
    state = service.initial_state(_state(plain), dataset_sha256="c" * 64)
    request = _request()
    candidate = service.build_candidate(state, request)
    decoded = decode_parameter_delta(candidate)
    owner = decoded.header.owner_shard
    successor = compose_parameter_delta(state.base_state.shard_models[owner], candidate)
    unknown_header = replace(
        decoded.header,
        backend="unknown-d3-backend",
        backend_version="unknown-v1",
    )
    unknown_candidate = parameter_delta_from_models(
        state.base_state.shard_models[owner],
        successor,
        unknown_header,
    )
    check = service.resolve_candidate(state, request, unknown_candidate)
    assert check.verdict is DependencyVerdict.INVALID
    assert check.reason == "backend identity mismatch"
