"""E2b contracts for the one-model GIF D3 backend."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as functional
from torch_geometric.data import Data

from deltacache.core import (
    CommitRoute,
    D3CheckpointGraphEraserAdapter,
    D3CheckpointGraphEraserConfig,
    D3GifAdapter,
    D3GifConfig,
    D3PlainGraphEraserAdapter,
    D3PlainGraphEraserConfig,
    DependencyVerdict,
    GraphAwareDeltaCache,
    decode_parameter_delta,
)
from deltacache.core.canonical import (
    compose_parameter_delta,
    parameter_delta_from_models,
)
from deltacache.state.backends.common import train_model
from deltacache.state.backends.gif_core import (
    GifHyperparameters,
    GifNodeUnlearnInfo,
    influence_update,
)
from deltacache.state.backends.grapheraser import (
    EMPTY_SHARD_HISTORY_DIGEST,
    GraphEraserState,
)
from deltacache.state.backends.common import new_model
from deltacache.state.contracts import DeletionRequest
from deltacache.state.graph_ops import delete_node, flatten_parameters


def _data() -> Data:
    generator = torch.Generator().manual_seed(811)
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


def _parameter_bytes(model: torch.nn.Module) -> bytes:
    return b"".join(
        tensor.detach().cpu().contiguous().numpy().tobytes(order="C")
        for _, tensor in sorted(model.state_dict().items())
    )


def _models_parameter_bytes(models: Iterable[torch.nn.Module]) -> tuple[bytes, ...]:
    return tuple(_parameter_bytes(model) for model in models)


def _gif_config(tmp_path) -> D3GifConfig:
    return D3GifConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id="e2b-gif-unit",
        seed=91827,
        device="cpu",
    )


def _checkpoint_config(tmp_path) -> D3CheckpointGraphEraserConfig:
    return D3CheckpointGraphEraserConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id="e2b-checkpoint-unit",
        seed=91827,
        device="cpu",
    )


def _plain_config(tmp_path) -> D3PlainGraphEraserConfig:
    return D3PlainGraphEraserConfig(
        dataset="cora",
        data_root=tmp_path,
        stream_id="e2b-plain-unit",
        seed=91827,
        device="cpu",
    )


def _state(
    adapter: D3GifAdapter | D3CheckpointGraphEraserAdapter | D3PlainGraphEraserAdapter,
) -> GraphEraserState:
    data = _data()
    assignment = adapter._partition(data)
    shard_count = 1 if isinstance(adapter, D3GifAdapter) else 20
    models: list[torch.nn.Module] = []
    for shard_id in range(shard_count):
        torch.manual_seed(1700 + shard_id)
        models.append(new_model(data, 64, dropout=0.5))
    return GraphEraserState(
        dataset="cora",
        stream_id="e2b-unit",
        data=data,
        shard_models=tuple(models),
        shard_assignment=assignment,
        shard_versions=tuple(0 for _ in range(shard_count)),
        step=0,
        graph_version=0,
        model_version=0,
        deleted_nodes=(),
        seed=adapter.config.seed,
        shard_history_digests=tuple(
            EMPTY_SHARD_HISTORY_DIGEST for _ in range(shard_count)
        ),
        shard_local_sequences=tuple(0 for _ in range(shard_count)),
    )


def _request() -> DeletionRequest:
    return DeletionRequest(request_id="e2b-r00", step=0, target_node=0)


def test_gif_influence_update_is_byte_deterministic_on_cpu() -> None:
    """Gate: identical state/request must produce byte-identical CPU results."""

    data = _data()
    model = train_model(
        data,
        data.train_mask,
        device=torch.device("cpu"),
        seed=20260718,
        epochs=3,
        hidden_channels=8,
        dropout=0.5,
    )
    original_bytes = _parameter_bytes(model)
    unlearned = delete_node(data, 0)
    info = GifNodeUnlearnInfo(deleted_nodes=(0,), influenced_nodes=(1, 2, 3))
    hyperparameters = GifHyperparameters()

    first = influence_update(
        copy.deepcopy(model),
        data,
        unlearned,
        info,
        hyperparameters,
    )
    second = influence_update(
        copy.deepcopy(model),
        data,
        unlearned,
        info,
        hyperparameters,
    )

    assert _parameter_bytes(model) == original_bytes
    assert _parameter_bytes(first) == _parameter_bytes(second)
    assert flatten_parameters(first).numpy().tobytes() == flatten_parameters(second).numpy().tobytes()
    first.eval()
    second.eval()
    with torch.no_grad():
        first_output = functional.softmax(first(unlearned.x, unlearned.edge_index), dim=1)
        second_output = functional.softmax(second(unlearned.x, unlearned.edge_index), dim=1)
    assert first_output.numpy().tobytes() == second_output.numpy().tobytes()


def test_gif_candidate_and_fresh_are_byte_exact(tmp_path) -> None:
    backend = D3GifAdapter(_gif_config(tmp_path))
    service = GraphAwareDeltaCache(backend)
    state = service.initial_state(_state(backend), dataset_sha256="d" * 64)
    request = _request()

    candidate = service.build_candidate(state, request)
    candidate_transition = service.apply_candidate(state, request, candidate)
    fresh_transition = service.apply_fresh(
        state.clone(),
        request,
        route=CommitRoute.FRESH_ORACLE,
    )

    header = decode_parameter_delta(candidate).header
    assert header.owner_shard == 0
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
    assert _models_parameter_bytes(candidate_state.shard_models) == _models_parameter_bytes(
        fresh_state.shard_models
    )


def test_gif_artifact_is_rejected_by_checkpoint_and_plain(tmp_path) -> None:
    gif = D3GifAdapter(_gif_config(tmp_path))
    checkpoint = D3CheckpointGraphEraserAdapter(_checkpoint_config(tmp_path))
    plain = D3PlainGraphEraserAdapter(_plain_config(tmp_path))
    gif_service = GraphAwareDeltaCache(gif)
    checkpoint_service = GraphAwareDeltaCache(checkpoint)
    plain_service = GraphAwareDeltaCache(plain)
    gif_state = gif_service.initial_state(_state(gif), dataset_sha256="e" * 64)
    checkpoint_state = checkpoint_service.initial_state(
        _state(checkpoint),
        dataset_sha256="e" * 64,
    )
    plain_state = plain_service.initial_state(_state(plain), dataset_sha256="e" * 64)
    request = _request()
    gif_candidate = gif_service.build_candidate(gif_state, request)

    checkpoint_check = checkpoint_service.resolve_candidate(
        checkpoint_state,
        request,
        gif_candidate,
    )
    plain_check = plain_service.resolve_candidate(
        plain_state,
        request,
        gif_candidate,
    )

    assert checkpoint_check.verdict is DependencyVerdict.INVALID
    assert checkpoint_check.reason == "backend identity mismatch"
    assert plain_check.verdict is DependencyVerdict.INVALID
    assert plain_check.reason == "backend identity mismatch"


def test_gif_unknown_identity_fails_closed(tmp_path) -> None:
    class UnknownIdentityGif(D3GifAdapter):
        d3_backend_name = "unknown-gif-backend"
        d3_backend_version = "unknown-v1"

    with pytest.raises(ValueError, match="unsupported D3 backend identity"):
        GraphAwareDeltaCache(UnknownIdentityGif(_gif_config(tmp_path)))

    gif = D3GifAdapter(_gif_config(tmp_path))
    service = GraphAwareDeltaCache(gif)
    state = service.initial_state(_state(gif), dataset_sha256="f" * 64)
    request = _request()
    candidate = service.build_candidate(state, request)
    decoded = decode_parameter_delta(candidate)
    successor = compose_parameter_delta(state.base_state.shard_models[0], candidate)
    unknown_header = replace(
        decoded.header,
        backend="unknown-gif-backend",
        backend_version="unknown-v1",
    )
    unknown_candidate = parameter_delta_from_models(
        state.base_state.shard_models[0],
        successor,
        unknown_header,
    )
    check = service.resolve_candidate(state, request, unknown_candidate)
    assert check.verdict is DependencyVerdict.INVALID
    assert check.reason == "backend identity mismatch"


def test_gif_state_reports_one_shard_without_padding(tmp_path) -> None:
    backend = D3GifAdapter(_gif_config(tmp_path))
    parent = _state(backend)
    service = GraphAwareDeltaCache(backend)
    state = service.initial_state(parent, dataset_sha256="1" * 64)

    assert backend.owner_shard(parent, 0) == 0
    assert len(parent.shard_models) == 1
    assert len(parent.shard_versions) == 1
    assert len(state.base_state.shard_models) == 1
    represented = state.represented_state_object()
    assert len(represented["shards"]) == 1
    assert [shard["shard_id"] for shard in represented["shards"]] == [0]
    assert state.export_folded_state().base_models_payload
