"""Checkpoint-assisted GraphEraser identity selected by the R1 gate."""

from __future__ import annotations

from dataclasses import dataclass

from ..graph_ops import delete_node
from ..interfaces import ArtifactEnvelope
from .common import fine_tune_model, stable_seed
from .grapheraser import GraphEraserAdapter, GraphEraserArtifact, GraphEraserConfig


@dataclass(frozen=True)
class CheckpointGraphEraserConfig(GraphEraserConfig):
    update_epochs: int = 20
    learning_rate: float = 0.01
    weight_decay: float = 5e-4

    def __post_init__(self) -> None:
        if self.update_epochs != 20:
            raise ValueError("checkpoint GraphEraser v1 is frozen to 20 update epochs")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("checkpoint GraphEraser optimizer settings are invalid")


class CheckpointGraphEraserAdapter(GraphEraserAdapter):
    """Warm-start each target update from the current owning-shard checkpoint."""

    name = "checkpoint_grapheraser"
    backend_version = "warm-start-random-balanced-grapheraser-e20-v1"
    initial_seed_namespace = "grapheraser"
    artifact_representation = "warm-start-replacement-shard-state"

    config: CheckpointGraphEraserConfig

    def __init__(self, config: CheckpointGraphEraserConfig) -> None:
        super().__init__(config)

    def _retrain_target(self, state, request):
        shard_id = self._target_shard(state, request.target_node)
        data = delete_node(state.data, request.target_node).cpu()
        shard_data = self._shard_data(data, state.shard_assignment, shard_id)
        model = fine_tune_model(
            state.shard_models[shard_id],
            shard_data,
            shard_data.train_mask,
            device=self.device,
            seed=stable_seed(
                state.seed,
                self.backend_version,
                shard_id,
                request.target_node,
            ),
            epochs=self.config.update_epochs,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        return shard_id, model, data

    def refresh_artifact(
        self,
        state,
        request,
        artifact: ArtifactEnvelope[GraphEraserArtifact],
    ) -> ArtifactEnvelope[GraphEraserArtifact]:
        """Rebuild one known artifact at the supplied current state."""

        self._validate_artifact(state, request, artifact)
        return self.build_artifact(state, request)
