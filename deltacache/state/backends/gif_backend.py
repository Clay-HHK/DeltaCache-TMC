"""Single-model node-unlearning backend using OpenGU GIF mathematics."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from ..contracts import DeletionRequest
from ..graph_ops import delete_node
from ..interfaces import BackendTransition
from ..outputs import PredictionOutput
from .gif_core import GifHyperparameters, GifNodeUnlearnInfo, influence_update
from .grapheraser import GraphEraserAdapter, GraphEraserConfig, GraphEraserState


@dataclass(frozen=True)
class GifConfig(GraphEraserConfig):
    """Configuration for one full-graph GCN plus the OpenGU GIF update."""

    num_shards: int = 1
    damping: float = 0.0
    scale: float = 1_000_000_000.0
    iteration_count: int = 100

    def __post_init__(self) -> None:
        if self.num_shards != 1:
            raise ValueError("GIF is a single-model backend with exactly one shard")
        # Reuse the core validation and keep every algorithm parameter visible
        # in the backend config rather than hardcoding it in update code.
        GifHyperparameters(
            damping=self.damping,
            scale=self.scale,
            iteration_count=self.iteration_count,
        )

    @property
    def gif_hyperparameters(self) -> GifHyperparameters:
        return GifHyperparameters(
            damping=self.damping,
            scale=self.scale,
            iteration_count=self.iteration_count,
        )


def influenced_nodes_for_deletion(data: object, target_node: int) -> tuple[int, ...]:
    """Return OpenGU's three-hop node-deletion influence set.

    This is the node task branch of ``gif.find_k_hops`` at
    ``Org_NDSS/OpenGU/GULib-master/unlearning/unlearning_methods/GIF/gif.py:686-710``:
    start from the deleted node, expand outgoing neighbors three times, then
    remove the deleted node itself from the influenced set.
    """

    if target_node < 0 or target_node >= int(data.num_nodes):
        raise ValueError("GIF target node is outside the graph")
    edge_index = data.edge_index.detach().cpu()
    influenced = torch.tensor([target_node], dtype=torch.int64)
    for _ in range(3):
        selected = torch.isin(edge_index[0], influenced)
        influenced = torch.unique(torch.cat((influenced, edge_index[1, selected])))
    neighbors = influenced[influenced != target_node]
    return tuple(int(node) for node in neighbors.tolist())


class GifBackend(GraphEraserAdapter):
    """One GCN whose deletion transition is a deterministic GIF update."""

    name = "gif"
    backend_version = "opengu-node-gif-influence-v1"
    initial_seed_namespace = "gif"
    artifact_representation = "influence-updated-single-model-state"

    config: GifConfig

    def __init__(self, config: GifConfig) -> None:
        super().__init__(config)

    def _partition(self, data: object) -> torch.Tensor:
        assignment = torch.full((int(data.num_nodes),), -1, dtype=torch.int64)
        assignment[data.train_mask.detach().cpu()] = 0
        return assignment

    def owner_shard(self, state: GraphEraserState, target_node: int) -> int:
        del state, target_node
        return 0

    def _retrain_target(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ) -> tuple[int, torch.nn.Module, object]:
        data = delete_node(state.data, request.target_node).cpu()
        info = GifNodeUnlearnInfo(
            deleted_nodes=(request.target_node,),
            influenced_nodes=influenced_nodes_for_deletion(
                state.data,
                request.target_node,
            ),
        )
        model = influence_update(
            state.shard_models[0],
            state.data,
            data,
            info,
            self.config.gif_hyperparameters,
        )
        return 0, model.cpu(), data

    def retrain_owner(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ) -> tuple[int, torch.nn.Module, object]:
        return self._retrain_target(state, request)

    def ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        if len(state.shard_models) != 1:
            raise ValueError("GIF state must contain exactly one model")
        output = self._ensemble_output(state)
        if output.probabilities.dtype != np.dtype(np.float32):
            raise TypeError("GIF backend probabilities must remain NumPy float32")
        return output

    def fresh_unlearn(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ) -> BackendTransition:
        """Run the same isolated influence update used by candidate building."""

        started = time.perf_counter()
        owner, model, data = self._retrain_target(state, request)
        return self._transition(state, request, owner, model, data, started)


__all__ = [
    "GifBackend",
    "GifConfig",
    "influenced_nodes_for_deletion",
]
