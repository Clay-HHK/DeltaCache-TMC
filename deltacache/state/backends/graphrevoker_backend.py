"""Twenty-shard GraphRevoker backend with parent-frozen method state."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..contracts import DeletionRequest
from ..interfaces import BackendTransition
from ..outputs import PredictionOutput
from .common import load_planetoid, stable_seed, train_model
from .grapheraser import (
    EMPTY_SHARD_HISTORY_DIGEST,
    GraphEraserAdapter,
    GraphEraserConfig,
    GraphEraserState,
    advance_shard_history,
)
from .graphrevoker_core import (
    collect_model_posteriors,
    deterministic_optimal_sample,
    fit_optimal_weights,
    frozen_weights_digest,
    gpa_partition,
    node_embeddings_from_model,
    validate_frozen_weights,
    weighted_aggregate,
)
from ..graph_ops import flatten_parameters


@dataclass(frozen=True)
class GraphRevokerConfig(GraphEraserConfig):
    """Visible parameters for the extracted GPA + optimal backend."""

    num_shards: int = 20
    partition_seed: int = 2024
    embedding_epochs: int = 100
    gpa_epochs: int = 10
    gpa_hidden_channels: int = 256
    gpa_learning_rate: float = 1e-3
    gpa_weight_decay: float = 1e-5
    shard_size_delta: float = 0.005
    optimal_epochs: int = 20
    optimal_learning_rate: float = 1e-3
    optimal_sample_limit: int = 1000
    model_arch: str = "gcn"

    def __post_init__(self) -> None:
        if self.num_shards != 20:
            raise ValueError("GraphRevoker D3 extraction requires exactly 20 shards")
        positive_ints = {
            "embedding_epochs": self.embedding_epochs,
            "gpa_epochs": self.gpa_epochs,
            "gpa_hidden_channels": self.gpa_hidden_channels,
            "optimal_epochs": self.optimal_epochs,
            "optimal_sample_limit": self.optimal_sample_limit,
        }
        if any(value <= 0 for value in positive_ints.values()):
            raise ValueError(
                "GraphRevoker epoch/width/sample parameters must be positive"
            )
        if (
            min(
                self.gpa_learning_rate,
                self.gpa_weight_decay,
                self.optimal_learning_rate,
            )
            <= 0.0
        ):
            raise ValueError("GraphRevoker optimization rates must be positive")
        if self.shard_size_delta < 0.0:
            raise ValueError("GraphRevoker shard_size_delta must be non-negative")
        if self.model_arch != "gcn":
            raise ValueError("GraphRevoker extraction freezes the shard model to GCN")


@dataclass
class GraphRevokerState(GraphEraserState):
    """GraphEraser model state plus immutable parent-learned optimal weights."""

    frozen_optimal_weights: torch.Tensor | None = None
    frozen_optimal_weights_digest: str = ""

    def __post_init__(self) -> None:
        assignment = self.shard_assignment
        if (
            not isinstance(assignment, torch.Tensor)
            or assignment.shape != (int(self.data.num_nodes),)
            or assignment.dtype is not torch.int64
            or assignment.device.type != "cpu"
        ):
            raise TypeError("GraphRevoker assignment must be aligned CPU int64")
        train_mask = self.data.train_mask.detach().cpu()
        deleted_mask = (
            getattr(
                self.data,
                "deleted_mask",
                torch.zeros(int(self.data.num_nodes), dtype=torch.bool),
            )
            .detach()
            .cpu()
        )
        if (assignment[~train_mask & ~deleted_mask] != -1).any():
            raise ValueError("GraphRevoker never-trained nodes must retain owner -1")
        parent_train_owners = assignment[train_mask | deleted_mask]
        if set(int(owner) for owner in parent_train_owners.tolist()) != set(
            range(len(self.shard_models))
        ):
            raise ValueError(
                "GraphRevoker assignment must populate every shard exactly by id"
            )
        if self.frozen_optimal_weights is None:
            raise ValueError("GraphRevoker state requires frozen optimal weights")
        validate_frozen_weights(
            self.frozen_optimal_weights,
            shard_count=len(self.shard_models),
        )
        actual = frozen_weights_digest(self.frozen_optimal_weights)
        if actual != self.frozen_optimal_weights_digest:
            raise ValueError("GraphRevoker frozen weight digest mismatch")


class GraphRevokerBackend(GraphEraserAdapter):
    """Cold owner retraining under one frozen GPA assignment and weight vector."""

    name = "graphrevoker"
    backend_version = "extracted-gpa-frozen-optimal-v1"
    initial_seed_namespace = "graphrevoker"
    artifact_representation = "replacement-shard-state-with-frozen-parent-structure"

    config: GraphRevokerConfig

    def __init__(self, config: GraphRevokerConfig) -> None:
        if not isinstance(config, GraphRevokerConfig):
            raise TypeError("GraphRevoker backend requires GraphRevokerConfig")
        super().__init__(config)

    def _partition(self, data: object) -> torch.Tensor:
        """Train the parent-only node encoder and GPA assignment exactly once."""

        embedding_model = train_model(
            data,
            data.train_mask,
            device=self.device,
            seed=stable_seed(self.config.seed, "graphrevoker-node-embedding"),
            epochs=self.config.embedding_epochs,
            hidden_channels=self.config.hidden_channels,
            learning_rate=0.01,
            weight_decay=5e-4,
            dropout=self.config.dropout,
            model_arch=self.config.model_arch,
        )
        embeddings = node_embeddings_from_model(
            embedding_model,
            data,
            device=self.device,
        )
        return gpa_partition(
            data,
            embeddings,
            num_shards=self.config.num_shards,
            seed=stable_seed(
                self.config.seed, self.config.partition_seed, "graphrevoker-gpa"
            ),
            epochs=self.config.gpa_epochs,
            hidden_channels=self.config.gpa_hidden_channels,
            learning_rate=self.config.gpa_learning_rate,
            weight_decay=self.config.gpa_weight_decay,
            shard_size_delta=self.config.shard_size_delta,
        )

    def _learn_parent_weights(
        self,
        data: object,
        models: tuple[torch.nn.Module, ...],
    ) -> torch.Tensor:
        sample = deterministic_optimal_sample(
            data.train_mask,
            sample_limit=self.config.optimal_sample_limit,
            seed=stable_seed(self.config.seed, "graphrevoker-optimal-sample"),
        )
        posteriors = collect_model_posteriors(
            models,
            data,
            device=self.device,
            node_ids=sample,
        )
        return fit_optimal_weights(
            posteriors,
            data.y.detach().cpu()[sample],
            epochs=self.config.optimal_epochs,
            learning_rate=self.config.optimal_learning_rate,
        )

    def _initial_state_for_data(self, data: object) -> GraphRevokerState:
        """Build all twenty models, then seal optimal weights into the parent."""

        parent_data = data.cpu()
        assignment = self._partition(parent_data)
        models: list[torch.nn.Module] = []
        for shard_id in range(self.config.num_shards):
            shard_data = self._shard_data(parent_data, assignment, shard_id)
            models.append(
                train_model(
                    shard_data,
                    shard_data.train_mask,
                    device=self.device,
                    seed=stable_seed(
                        self.config.seed,
                        self.initial_seed_namespace,
                        shard_id,
                    ),
                    epochs=self.config.shard_epochs,
                    hidden_channels=self.config.hidden_channels,
                    dropout=self.config.dropout,
                    model_arch=self.config.model_arch,
                )
            )
        frozen_models = tuple(models)
        weights = self._learn_parent_weights(parent_data, frozen_models)
        return GraphRevokerState(
            dataset=self.config.dataset.lower(),
            stream_id=self.config.stream_id,
            data=parent_data,
            shard_models=frozen_models,
            shard_assignment=assignment,
            shard_versions=tuple(0 for _ in frozen_models),
            step=0,
            graph_version=0,
            model_version=0,
            deleted_nodes=(),
            seed=self.config.seed,
            shard_history_digests=tuple(
                EMPTY_SHARD_HISTORY_DIGEST for _ in frozen_models
            ),
            shard_local_sequences=tuple(0 for _ in frozen_models),
            frozen_optimal_weights=weights,
            frozen_optimal_weights_digest=frozen_weights_digest(weights),
        )

    def initial_state(self) -> GraphRevokerState:
        data = load_planetoid(
            self.config.dataset,
            Path(self.config.data_root),
            force_random_split=self.config.force_random_split,
            split_seed=self.config.dataset_split_seed,
        ).cpu()
        return self._initial_state_for_data(data)

    def _validated_weights(self, state: GraphEraserState) -> torch.Tensor:
        if (
            not isinstance(state, GraphRevokerState)
            or state.frozen_optimal_weights is None
        ):
            raise TypeError("GraphRevoker requires GraphRevokerState")
        weights = validate_frozen_weights(
            state.frozen_optimal_weights,
            shard_count=len(state.shard_models),
        )
        if frozen_weights_digest(weights) != state.frozen_optimal_weights_digest:
            raise ValueError(
                "GraphRevoker frozen weights changed after parent initialization"
            )
        return weights

    def _ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        weights = self._validated_weights(state)
        posteriors: list[torch.Tensor] = []
        for shard_id, model in enumerate(state.shard_models):
            shard_data = self._shard_data(
                state.data,
                state.shard_assignment,
                shard_id,
            ).to(self.device)
            working = copy.deepcopy(model).to(self.device).eval()
            with torch.no_grad():
                posteriors.append(
                    torch.softmax(working(shard_data.x, shard_data.edge_index), dim=1)
                )
        probabilities = weighted_aggregate(posteriors, weights).detach().cpu()
        deleted = getattr(
            state.data,
            "deleted_mask",
            torch.zeros(int(state.data.num_nodes), dtype=torch.bool),
        )
        eval_mask = state.data.test_mask.detach().cpu() & ~deleted.detach().cpu()
        prediction = probabilities.argmax(dim=1)
        labels = state.data.y.detach().cpu()
        accuracy = float((prediction[eval_mask] == labels[eval_mask]).float().mean())
        parameters = torch.cat(
            [flatten_parameters(model) for model in state.shard_models]
        ).numpy()
        output = PredictionOutput(
            probabilities=probabilities.numpy(),
            parameters=parameters,
            eval_mask=eval_mask.numpy(),
            accuracy=accuracy,
        )
        if output.probabilities.dtype != np.dtype(np.float32):
            raise TypeError("GraphRevoker probabilities must remain NumPy float32")
        return output

    def _transition(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
        shard_id: int,
        model: torch.nn.Module,
        data: object,
        started: float,
    ) -> BackendTransition:
        weights = self._validated_weights(state)
        models = list(state.shard_models)
        models[shard_id] = model.cpu()
        versions = list(state.shard_versions)
        versions[shard_id] += 1
        histories, sequences = advance_shard_history(
            state,
            shard_id,
            request.target_node,
        )
        next_state = GraphRevokerState(
            dataset=state.dataset,
            stream_id=state.stream_id,
            data=data.cpu(),
            shard_models=tuple(models),
            shard_assignment=state.shard_assignment,
            shard_versions=tuple(versions),
            step=state.step + 1,
            graph_version=state.graph_version + 1,
            model_version=state.model_version + 1,
            deleted_nodes=tuple(sorted((*state.deleted_nodes, request.target_node))),
            seed=state.seed,
            shard_history_digests=histories,
            shard_local_sequences=sequences,
            frozen_optimal_weights=weights,
            frozen_optimal_weights_digest=state.frozen_optimal_weights_digest,
        )
        return BackendTransition(
            output=self._ensemble_output(next_state),
            next_state=next_state,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def fresh_unlearn(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ) -> BackendTransition:
        """Run Fresh on an isolated clone; parent assignment/weights remain sealed."""

        return super().fresh_unlearn(self.clone_state(state), request)


__all__ = [
    "GraphRevokerBackend",
    "GraphRevokerConfig",
    "GraphRevokerState",
]
