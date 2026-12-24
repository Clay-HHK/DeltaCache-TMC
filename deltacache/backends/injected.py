"""Backends whose graph is supplied by the dataset loader: checkpoint, plain, GIF and GraphRevoker-style."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch_geometric.data import Data

from deltacache.core import (
    D3CheckpointGraphEraserAdapter,
    D3GifAdapter,
    D3GraphRevokerAdapter,
    D3PlainGraphEraserAdapter,
)
from deltacache.core.backend import D3GraphEraserExecutionMixin
from deltacache.state.backends.graphrevoker_backend import GraphRevokerBackend
from deltacache.core.capabilities import D3_CHECKPOINT_SAGE_BACKEND, D3_PLAIN_SAGE_BACKEND
from deltacache.state.backends.common import stable_seed, train_model
from deltacache.state.backends.gif_core import GifHyperparameters
from deltacache.state.backends.grapheraser import (
    EMPTY_SHARD_HISTORY_DIGEST,
    GraphEraserAdapter,
    GraphEraserState,
)
from deltacache.state.graph_ops import flatten_parameters
from deltacache.state.outputs import PredictionOutput


@dataclass(frozen=True)
class BackendConfig:
    dataset: str
    data_root: str | Path
    stream_id: str
    seed: int
    device: str
    hidden_channels: int = 64
    num_shards: int = 20
    shard_epochs: int = 100
    dropout: float = 0.5
    force_random_split: bool = True
    dataset_split_seed: int = 2024
    update_epochs: int = 20
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    partition_seed: int = 2024
    damping: float = 0.0
    scale: float = 1_000_000_000.0
    iteration_count: int = 100
    model_arch: str = "gcn"
    embedding_epochs: int = 100
    gpa_epochs: int = 10
    gpa_hidden_channels: int = 256
    gpa_learning_rate: float = 1e-3
    gpa_weight_decay: float = 1e-5
    shard_size_delta: float = 0.005
    optimal_epochs: int = 20
    optimal_learning_rate: float = 1e-3
    optimal_sample_limit: int = 1000
    reuse_owner_predictions: bool = False

    def __post_init__(self) -> None:
        if self.model_arch not in {"gcn", "sage"}:
            raise ValueError(f"unsupported model architecture: {self.model_arch!r}")
        if min(
            self.embedding_epochs,
            self.gpa_epochs,
            self.gpa_hidden_channels,
            self.optimal_epochs,
            self.optimal_sample_limit,
        ) <= 0:
            raise ValueError("GraphRevoker optimization counts must be positive")

    @property
    def gif_hyperparameters(self) -> GifHyperparameters:
        return GifHyperparameters(
            damping=self.damping,
            scale=self.scale,
            iteration_count=self.iteration_count,
        )


class _InjectedGraphEraserMixin:
    """D3 execution shell whose parent graph is supplied by the loader."""

    def __init__(self, config: BackendConfig, data: Data) -> None:
        descriptor = self._bind_configured_backend(config)
        if config.model_arch != "gcn" and descriptor not in (D3_CHECKPOINT_SAGE_BACKEND, D3_PLAIN_SAGE_BACKEND):
            raise ValueError("model_arch='sage' is supported only by the checkpoint and plain-SAGE backends")
        if not 1 <= config.num_shards <= descriptor.shard_count:
            raise ValueError(
                "active shard count must be in "
                f"[1,{descriptor.shard_count}] for {descriptor.name}"
            )
        GraphEraserAdapter.__init__(self, config)  # bypass frozen Cora/PubMed config guard
        self.config = config  # type: ignore[assignment]
        self._data = copy.deepcopy(data).cpu()
        self.active_shard_count = int(config.num_shards)
        self.physical_shard_count = descriptor.shard_count
        self.reset_prediction_cache()

    def reset_prediction_cache(self) -> None:
        """Reset opt-in memoization at an independent experiment boundary."""
        self._owner_prediction_cache = None
        self._cold_tensor_digests = None
        if self.config.reuse_owner_predictions:
            from deltacache.core.prediction_reuse import ExactOwnerPredictionCache
            self._owner_prediction_cache = ExactOwnerPredictionCache(self)

    def _partition(self, data: Data) -> torch.Tensor:
        train_nodes = torch.sort(data.train_mask.cpu().nonzero(as_tuple=True)[0]).values
        if len(train_nodes) < self.active_shard_count:
            raise ValueError("fixed partition requires one train node per active shard")
        generator = torch.Generator().manual_seed(self.config.partition_seed)
        shuffled = train_nodes[torch.randperm(len(train_nodes), generator=generator)]
        assignment = torch.full((int(data.num_nodes),), -1, dtype=torch.int64)
        for shard_id, nodes in enumerate(torch.tensor_split(shuffled, self.active_shard_count)):
            if not len(nodes):
                raise ValueError("partition produced an empty active shard")
            assignment[nodes] = shard_id
        return assignment

    def initial_state(self) -> GraphEraserState:
        data = copy.deepcopy(self._data).cpu()
        assignment = self._partition(data)
        models: list[torch.nn.Module] = []
        for shard_id in range(self.active_shard_count):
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
                    model_arch=self.config.model_arch,
                )
            )
        # Checkpoint/plain smoke retain their historical 20-slot compatibility
        # padding. A backend whose descriptor declares one shard (GIF) already
        # has its full physical state and never enters this loop.
        while len(models) < self.physical_shard_count:
            models.append(copy.deepcopy(models[len(models) % self.active_shard_count]))
        return GraphEraserState(
            dataset=self.config.dataset,
            stream_id=self.config.stream_id,
            data=data,
            shard_models=tuple(models),
            shard_assignment=assignment,
            shard_versions=tuple(0 for _ in range(self.physical_shard_count)),
            step=0,
            graph_version=0,
            model_version=0,
            deleted_nodes=(),
            seed=self.config.seed,
            shard_history_digests=tuple(
                EMPTY_SHARD_HISTORY_DIGEST for _ in range(self.physical_shard_count)
            ),
            shard_local_sequences=tuple(0 for _ in range(self.physical_shard_count)),
        )

    def _ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        if self._owner_prediction_cache is not None:
            return self._owner_prediction_cache.output(state)
        data = state.data
        node_count = int(data.num_nodes)
        assignment = state.shard_assignment.detach().cpu()
        test_mask = data.test_mask.detach().cpu()
        edges = data.edge_index.detach().cpu()
        features = data.x.detach().to(self.device)
        probabilities = torch.zeros(
            (node_count, int(data.y.max().item()) + 1),
            device=self.device,
        )
        active_models = state.shard_models[: self.active_shard_count]
        for shard_id, model in enumerate(active_models):
            allowed = (assignment == shard_id) | test_mask
            shard_edges = edges[:, allowed[edges[0]] & allowed[edges[1]]].to(self.device)
            with torch.no_grad():
                probabilities += functional.softmax(
                    self._functional_model_output(model, features, shard_edges), dim=1
                )
        probabilities /= len(active_models)
        deleted = getattr(data, "deleted_mask", torch.zeros(node_count, dtype=torch.bool))
        eval_mask = test_mask & ~deleted.detach().cpu()
        probabilities_cpu = probabilities.cpu()
        prediction = probabilities_cpu.argmax(dim=1)
        labels = data.y.detach().cpu()
        accuracy = float((prediction[eval_mask] == labels[eval_mask]).float().mean())
        parameters = torch.cat([flatten_parameters(model) for model in active_models]).numpy()
        output = PredictionOutput(
            probabilities=probabilities_cpu.numpy(),
            parameters=parameters,
            eval_mask=eval_mask.numpy(),
            accuracy=accuracy,
        )
        if output.probabilities.dtype != np.dtype(np.float32):
            raise TypeError("backend probabilities must remain NumPy float32")
        return output


class CheckpointGraphEraserAdapter(
    _InjectedGraphEraserMixin,
    D3CheckpointGraphEraserAdapter,
):
    """Dataset-injected warm-start checkpoint backend."""


class PlainGraphEraserAdapter(
    _InjectedGraphEraserMixin,
    D3PlainGraphEraserAdapter,
):
    """Dataset-injected cold owner-shard retrain backend."""

    d3_prediction_semantics = "e1-mean-probabilities/v1"


class GifAdapter(
    _InjectedGraphEraserMixin,
    D3GifAdapter,
):
    """Dataset-injected one-model GIF backend."""


class GraphRevokerAdapter(
    _InjectedGraphEraserMixin,
    D3GraphRevokerAdapter,
):
    """Dataset-injected GraphRevoker with a genuine twenty-shard GPA parent."""

    def _partition(self, data: Data) -> torch.Tensor:
        return GraphRevokerBackend._partition(self, data)

    def initial_state(self) -> GraphEraserState:
        return GraphRevokerBackend._initial_state_for_data(
            self,
            copy.deepcopy(self._data).cpu(),
        )

    def _ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        return D3GraphEraserExecutionMixin._ensemble_output(self, state)


__all__ = [
    "BackendConfig",
    "CheckpointGraphEraserAdapter",
    "GifAdapter",
    "GraphRevokerAdapter",
    "PlainGraphEraserAdapter",
]
