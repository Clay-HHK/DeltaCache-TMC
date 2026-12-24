"""Shard-versioned GraphEraser prototype adapter."""

from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as functional

from ..contracts import (
    ArtifactDescriptor,
    CertificateStatus,
    DependencyCertificate,
    ServiceStateId,
)
from ..graph_ops import delete_node, flatten_parameters, parameter_layout_fingerprint
from ..interfaces import ArtifactEnvelope, BackendTransition
from ..outputs import PredictionOutput
from .common import (
    load_planetoid,
    new_model,
    payload_bytes,
    stable_seed,
    train_model,
)

_SHARD_HISTORY_DOMAIN = "grapheraser-shard-history-v1"
EMPTY_SHARD_HISTORY_DIGEST = hashlib.sha256(
    f"{_SHARD_HISTORY_DOMAIN}|empty".encode()
).hexdigest()


def exact_shard_data(data, assignment: torch.Tensor, shard_id: int):
    """Build one shard graph with exactly the GraphEraser backend semantics.

    This helper intentionally mirrors the original ``_shard_data`` operation:
    a shard sees its assigned training nodes and every retained test node, and
    keeps only edges whose two endpoints are both visible.  It is deliberately
    separate from ``preindex_shard_edges`` because that helper indexes edges
    incident to a shard and therefore has different semantics.

    The returned graph is an isolated clone and the input graph and assignment
    are never mutated.
    """

    if shard_id < 0:
        raise ValueError("shard_id must be non-negative")
    assignment_cpu = assignment.detach().cpu()
    if len(assignment_cpu) != int(data.num_nodes):
        raise ValueError("shard assignment must contain one entry per graph node")
    test_mask = data.test_mask.detach().cpu()
    if len(test_mask) != int(data.num_nodes):
        raise ValueError("test mask must contain one entry per graph node")

    shard_data = data.clone()
    allowed = (assignment_cpu == shard_id) | test_mask
    edge_index = data.edge_index.detach().cpu()
    edge_keep = allowed[edge_index[0]] & allowed[edge_index[1]]
    shard_data.edge_index = edge_index[:, edge_keep]
    shard_data.train_mask = data.train_mask.detach().cpu() & (assignment_cpu == shard_id)
    return shard_data


@dataclass
class GraphEraserState:
    dataset: str
    stream_id: str
    data: object
    shard_models: tuple[torch.nn.Module, ...]
    shard_assignment: torch.Tensor
    shard_versions: tuple[int, ...]
    step: int
    graph_version: int
    model_version: int
    deleted_nodes: tuple[int, ...]
    seed: int
    shard_history_digests: tuple[str, ...] = ()
    shard_local_sequences: tuple[int, ...] = ()


def normalized_shard_history(
    state: GraphEraserState,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return validated per-shard history for old and new state snapshots.

    Legacy synthetic states predate the append-only history fields and use the
    dataclass defaults.  They normalize to one empty digest and local sequence
    zero per shard without changing the frozen ``ServiceStateId`` fingerprint.
    """

    shard_count = len(state.shard_models)
    if state.deleted_nodes and (
        not state.shard_history_digests or not state.shard_local_sequences
    ):
        raise ValueError(
            "legacy non-initial GraphEraser state has no ordered shard history"
        )
    digests = state.shard_history_digests or tuple(
        EMPTY_SHARD_HISTORY_DIGEST for _ in range(shard_count)
    )
    sequences = state.shard_local_sequences or tuple(0 for _ in range(shard_count))
    if len(digests) != shard_count or len(sequences) != shard_count:
        raise ValueError("per-shard history must match the state shard count")
    if any(sequence < 0 for sequence in sequences):
        raise ValueError("per-shard local sequences must be non-negative")
    for digest in digests:
        if len(digest) != 64:
            raise ValueError("per-shard history digests must be SHA256 hex strings")
        try:
            decoded = bytes.fromhex(digest)
        except ValueError as error:
            raise ValueError(
                "per-shard history digests must be SHA256 hex strings"
            ) from error
        if decoded.hex() != digest:
            raise ValueError("per-shard history digests must use canonical lowercase hex")
    if any(
        (sequence == 0) != (digest == EMPTY_SHARD_HISTORY_DIGEST)
        for digest, sequence in zip(digests, sequences, strict=True)
    ):
        raise ValueError("empty shard history digests must match local sequence zero")
    if sum(sequences) != len(state.deleted_nodes):
        raise ValueError("shard local sequences must account for every deleted node")
    return tuple(digests), tuple(sequences)


def advance_shard_history(
    state: GraphEraserState,
    shard_id: int,
    target_node: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Advance only the owning shard's append-only deletion history.

    The digest binds the prior digest, next shard-local sequence, and target.
    It intentionally excludes the global request step so two global layouts
    with the same shard-local subsequence produce the same shard dependency.
    """

    digests, sequences = normalized_shard_history(state)
    if shard_id < 0 or shard_id >= len(digests):
        raise ValueError("owner shard is outside the state shard range")
    if target_node < 0:
        raise ValueError("history target node must be non-negative")
    next_sequence = sequences[shard_id] + 1
    payload = (
        f"{_SHARD_HISTORY_DOMAIN}|{digests[shard_id]}|"
        f"{next_sequence}|{target_node}"
    )
    next_digests = list(digests)
    next_sequences = list(sequences)
    next_digests[shard_id] = hashlib.sha256(payload.encode()).hexdigest()
    next_sequences[shard_id] = next_sequence
    return tuple(next_digests), tuple(next_sequences)


@dataclass(frozen=True)
class GraphEraserArtifact:
    shard_id: int
    build_shard_version: int
    state_dict: dict[str, torch.Tensor]


@dataclass(frozen=True)
class GraphEraserConfig:
    dataset: str
    data_root: str | Path
    stream_id: str
    seed: int
    device: str = "cuda"
    hidden_channels: int = 16
    num_shards: int = 4
    shard_epochs: int = 100
    dropout: float = 0.0
    force_random_split: bool = False
    dataset_split_seed: int = 2024


class GraphEraserAdapter:
    name = "grapheraser"
    backend_version = "random-balanced-grapheraser-core-v2"
    initial_seed_namespace = "grapheraser"
    artifact_representation = "replacement-shard-state"

    def __init__(self, config: GraphEraserConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)

    def _partition(self, data) -> torch.Tensor:
        train_nodes = data.train_mask.nonzero(as_tuple=True)[0]
        generator = torch.Generator().manual_seed(self.config.seed)
        shuffled = train_nodes[torch.randperm(len(train_nodes), generator=generator)]
        assignment = torch.full((int(data.num_nodes),), -1, dtype=torch.long)
        for shard_id, nodes in enumerate(torch.tensor_split(shuffled, self.config.num_shards)):
            assignment[nodes] = shard_id
        return assignment

    def _shard_data(self, data, assignment, shard_id: int):
        return exact_shard_data(data, assignment, shard_id)

    def initial_state(self) -> GraphEraserState:
        data = load_planetoid(
            self.config.dataset,
            self.config.data_root,
            force_random_split=self.config.force_random_split,
            split_seed=self.config.dataset_split_seed,
        ).cpu()
        assignment = self._partition(data)
        models = []
        for shard_id in range(self.config.num_shards):
            shard_data = self._shard_data(data, assignment, shard_id)
            models.append(
                train_model(
                    shard_data,
                    shard_data.train_mask,
                    device=self.device,
                    seed=stable_seed(self.config.seed, self.initial_seed_namespace, shard_id),
                    epochs=self.config.shard_epochs,
                    hidden_channels=self.config.hidden_channels,
                    dropout=self.config.dropout,
                    model_arch=getattr(self.config, "model_arch", "gcn"),
                )
            )
        return GraphEraserState(
            dataset=self.config.dataset.lower(),
            stream_id=self.config.stream_id,
            data=data,
            shard_models=tuple(models),
            shard_assignment=assignment,
            shard_versions=tuple(0 for _ in models),
            step=0,
            graph_version=0,
            model_version=0,
            deleted_nodes=(),
            seed=self.config.seed,
            shard_history_digests=tuple(
                EMPTY_SHARD_HISTORY_DIGEST for _ in models
            ),
            shard_local_sequences=tuple(0 for _ in models),
        )

    def state_id(self, state: GraphEraserState) -> ServiceStateId:
        dependencies = tuple(
            (f"shard:{shard_id:02d}", version)
            for shard_id, version in enumerate(state.shard_versions)
        )
        return ServiceStateId(
            dataset=state.dataset,
            backend=self.name,
            stream_id=state.stream_id,
            step=state.step,
            graph_version=state.graph_version,
            model_version=state.model_version,
            deleted_nodes=state.deleted_nodes,
            dependency_versions=dependencies,
        )

    def clone_state(self, state: GraphEraserState) -> GraphEraserState:
        return copy.deepcopy(state)

    def _target_shard(self, state: GraphEraserState, target_node: int) -> int:
        shard_id = int(state.shard_assignment[target_node])
        if shard_id < 0:
            raise ValueError("GraphEraser requests must target a training-shard node")
        return shard_id

    def _layout(self, state: GraphEraserState) -> str:
        payload = f"{len(state.shard_models)}|{parameter_layout_fingerprint(state.shard_models[0])}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def _model_fingerprint(self, state: GraphEraserState) -> str:
        digest = hashlib.sha256(self._layout(state).encode())
        for model in state.shard_models:
            digest.update(flatten_parameters(model).numpy().tobytes())
        return digest.hexdigest()

    def dependency_certificate(self, state, request, artifact) -> DependencyCertificate:
        self._validate_artifact(state, request, artifact)
        shard_id = artifact.payload.shard_id
        current_version = state.shard_versions[shard_id]
        if current_version == artifact.payload.build_shard_version:
            status = CertificateStatus.VALID
            reason = "target shard version is unchanged"
        else:
            status = CertificateStatus.INVALID
            reason = (
                f"target shard advanced from {artifact.payload.build_shard_version} "
                f"to {current_version}"
            )
        return DependencyCertificate(
            status=status,
            policy_name="grapheraser-shard-version",
            reason=reason,
            checked_dependencies=artifact.descriptor.dependency_signature,
        )

    def _retrain_target(self, state, request):
        shard_id = self._target_shard(state, request.target_node)
        data = delete_node(state.data, request.target_node).cpu()
        shard_data = self._shard_data(data, state.shard_assignment, shard_id)
        model = train_model(
            shard_data,
            shard_data.train_mask,
            device=self.device,
            seed=stable_seed(state.seed, self.initial_seed_namespace, shard_id),
            epochs=self.config.shard_epochs,
            hidden_channels=self.config.hidden_channels,
            dropout=self.config.dropout,
            model_arch=getattr(self.config, "model_arch", "gcn"),
        )
        return shard_id, model, data

    def build_artifact(self, state, request) -> ArtifactEnvelope[GraphEraserArtifact]:
        shard_id, updated_model, _ = self._retrain_target(state, request)
        state_dict = {
            name: tensor.detach().cpu().clone()
            for name, tensor in updated_model.state_dict().items()
        }
        payload = GraphEraserArtifact(
            shard_id=shard_id,
            build_shard_version=state.shard_versions[shard_id],
            state_dict=state_dict,
        )
        return ArtifactEnvelope(
            descriptor=ArtifactDescriptor(
                artifact_id=f"{self.name}-{state.stream_id}-{request.target_node}-s{state.step}",
                backend=self.name,
                target_node=request.target_node,
                built_step=state.step,
                built_state_fingerprint=self.state_id(state).fingerprint,
                payload_bytes=payload_bytes(tuple(state_dict.values())),
                backend_version=self.backend_version,
                model_fingerprint=self._model_fingerprint(state),
                parameter_layout_fingerprint=self._layout(state),
                representation=self.artifact_representation,
                dependency_signature=(f"shard:{shard_id:02d}:{state.shard_versions[shard_id]}",),
            ),
            payload=payload,
        )

    def _validate_artifact(self, state, request, artifact) -> None:
        if artifact.descriptor.backend != self.name:
            raise ValueError("GraphEraser artifact backend mismatch")
        if artifact.descriptor.target_node != request.target_node:
            raise ValueError("GraphEraser artifact target mismatch")
        if artifact.descriptor.parameter_layout_fingerprint != self._layout(state):
            raise ValueError("GraphEraser artifact parameter layout mismatch")

    def _ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        data = copy.deepcopy(state.data).to(self.device)
        probabilities = torch.zeros(
            (int(data.num_nodes), int(data.y.max()) + 1), device=self.device
        )
        for shard_id, model in enumerate(state.shard_models):
            shard_data = self._shard_data(state.data, state.shard_assignment, shard_id).to(
                self.device
            )
            working_model = copy.deepcopy(model).to(self.device).eval()
            with torch.no_grad():
                probabilities += functional.softmax(
                    working_model(shard_data.x, shard_data.edge_index), dim=1
                )
        probabilities /= len(state.shard_models)
        deleted = getattr(
            state.data,
            "deleted_mask",
            torch.zeros(int(state.data.num_nodes), dtype=torch.bool),
        )
        eval_mask = state.data.test_mask.cpu() & ~deleted.cpu()
        prediction = probabilities.cpu().argmax(dim=1)
        accuracy = float((prediction[eval_mask] == state.data.y.cpu()[eval_mask]).float().mean())
        parameters = torch.cat([flatten_parameters(model) for model in state.shard_models]).numpy()
        return PredictionOutput(
            probabilities=probabilities.cpu().numpy(),
            parameters=parameters,
            eval_mask=eval_mask.numpy(),
            accuracy=accuracy,
        )

    def _transition(self, state, request, shard_id, model, data, started):
        models = list(state.shard_models)
        models[shard_id] = model.cpu()
        versions = list(state.shard_versions)
        versions[shard_id] += 1
        history_digests, local_sequences = advance_shard_history(
            state,
            shard_id,
            request.target_node,
        )
        next_state = GraphEraserState(
            dataset=state.dataset,
            stream_id=state.stream_id,
            data=data.cpu(),
            shard_models=tuple(models),
            shard_assignment=state.shard_assignment.clone(),
            shard_versions=tuple(versions),
            step=state.step + 1,
            graph_version=state.graph_version + 1,
            model_version=state.model_version + 1,
            deleted_nodes=tuple(sorted((*state.deleted_nodes, request.target_node))),
            seed=state.seed,
            shard_history_digests=history_digests,
            shard_local_sequences=local_sequences,
        )
        return BackendTransition(
            output=self._ensemble_output(next_state),
            next_state=next_state,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def apply_artifact(self, state, request, artifact) -> BackendTransition:
        started = time.perf_counter()
        self._validate_artifact(state, request, artifact)
        shard_id = artifact.payload.shard_id
        model = new_model(
            state.data,
            self.config.hidden_channels,
            dropout=self.config.dropout,
        )
        model.load_state_dict(artifact.payload.state_dict)
        data = delete_node(state.data, request.target_node)
        return self._transition(state, request, shard_id, model, data, started)

    def fresh_unlearn(self, state, request) -> BackendTransition:
        started = time.perf_counter()
        shard_id, model, data = self._retrain_target(state, request)
        return self._transition(state, request, shard_id, model, data, started)
