"""Fixed-partition CheckpointGraphEraser backend for DeltaCache D3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from deltacache.state.backends.checkpoint_grapheraser import (
    CheckpointGraphEraserAdapter,
    CheckpointGraphEraserConfig,
)
from deltacache.state.backends.grapheraser import GraphEraserState
from deltacache.state.backends.graphrevoker_core import (
    frozen_weights_digest,
    validate_frozen_weights,
    weighted_aggregate,
)
from deltacache.state.contracts import DeletionRequest
from deltacache.state.graph_ops import flatten_parameters
from deltacache.state.outputs import PredictionOutput

from .capabilities import (
    D3BackendDescriptor,
    D3_CHECKPOINT_BACKEND,
    D3_CHECKPOINT_SAGE_BACKEND,
    checkpoint_descriptor_for_model_arch,
    descriptor_for_identity,
)

D3_BACKEND_NAME = D3_CHECKPOINT_BACKEND.name
D3_BACKEND_VERSION = D3_CHECKPOINT_BACKEND.version
D3_SAGE_BACKEND_VERSION = D3_CHECKPOINT_SAGE_BACKEND.version


@dataclass(frozen=True)
class D3CheckpointGraphEraserConfig(CheckpointGraphEraserConfig):
    """The exact single-backend configuration frozen for D3.

    ``device='cpu'`` remains legal for readiness unit tests. Empirical runners
    independently enforce the CUDA execution environment.
    """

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
    model_arch: str = "gcn"

    def __post_init__(self) -> None:
        super().__post_init__()
        checkpoint_descriptor_for_model_arch(self.model_arch)
        if self.dataset.lower() not in {"cora", "pubmed"}:
            raise ValueError("D3 supports only the frozen Cora and PubMed datasets")
        expected = {
            "hidden_channels": 64,
            "num_shards": 20,
            "shard_epochs": 100,
            "dropout": 0.5,
            "force_random_split": True,
            "dataset_split_seed": 2024,
            "update_epochs": 20,
            "learning_rate": 0.01,
            "weight_decay": 5e-4,
            "partition_seed": 2024,
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ValueError(f"D3 {field_name} is frozen to {expected_value!r}")


class D3GraphEraserExecutionMixin:
    """Fixed-partition and exact-ensemble conventions shared by D3 backends.

    The inherited replacement-artifact API is deliberately disabled. D3 may
    call only the training, fresh-unlearning, state-cloning, shard-data and
    ensemble helpers through the explicit wrappers below.
    """

    def _configured_backend_descriptor(self, config: object) -> D3BackendDescriptor:
        del config
        return descriptor_for_identity(self.d3_backend_name, self.d3_backend_version)

    def _bind_configured_backend(self, config: object) -> D3BackendDescriptor:
        """Bind one instance to the descriptor selected by its frozen config."""

        descriptor = self._configured_backend_descriptor(config)
        self.name = descriptor.name
        self.backend_version = descriptor.version
        self.d3_backend_name = descriptor.name
        self.d3_backend_version = descriptor.version
        self.d3_config_digest = descriptor.config_digest
        self.d3_partition_semantics = descriptor.partition_semantics
        return descriptor

    def _partition(self, data) -> torch.Tensor:
        train_nodes = data.train_mask.detach().cpu().nonzero(as_tuple=True)[0]
        train_nodes = torch.sort(train_nodes).values
        if len(train_nodes) < self.config.num_shards:
            raise ValueError("D3 fixed partition requires at least one train node per shard")
        generator = torch.Generator().manual_seed(self.config.partition_seed)
        shuffled = train_nodes[torch.randperm(len(train_nodes), generator=generator)]
        assignment = torch.full((int(data.num_nodes),), -1, dtype=torch.int64, device="cpu")
        for shard_id, nodes in enumerate(torch.tensor_split(shuffled, self.config.num_shards)):
            if not len(nodes):
                raise ValueError("D3 fixed partition produced an empty shard")
            assignment[nodes] = shard_id
        return assignment

    def build_artifact(self, state, request):  # pragma: no cover - guard only
        del state, request
        raise RuntimeError("legacy full-replacement GraphEraser artifacts are forbidden in D3")

    def apply_artifact(self, state, request, artifact):  # pragma: no cover - guard only
        del state, request, artifact
        raise RuntimeError("legacy full-replacement GraphEraser artifacts are forbidden in D3")

    def refresh_artifact(self, state, request, artifact):  # pragma: no cover - guard only
        del state, request, artifact
        raise RuntimeError("legacy full-replacement GraphEraser artifacts are forbidden in D3")

    def owner_shard(self, state: GraphEraserState, target_node: int) -> int:
        return self._target_shard(state, target_node)

    def retrain_owner(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ):
        """Return the same deterministic owner successor used by Fresh."""

        return self._retrain_target(state, request)

    def _functional_model_output(
        self,
        model: torch.nn.Module,
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate one shard without cloning or mutating its checkpoint model."""

        training_flags = tuple((module, module.training) for module in model.modules())
        device_state = {
            name: value.detach().to(self.device)
            for name, value in model.named_parameters()
        }
        device_state.update(
            {
                name: value.detach().to(self.device)
                for name, value in model.named_buffers()
            }
        )
        try:
            model.eval()
            return torch.func.functional_call(
                model,
                device_state,
                (features, edge_index),
                strict=True,
            )
        finally:
            for module, training in training_flags:
                module.training = training

    def _ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        """Run the exact ensemble without cloning/transferring full data 20 times.

        The inherited implementation constructs one complete ``Data`` clone per
        shard and transfers every node feature, label, and mask with that clone.
        Only ``x`` and the shard-filtered ``edge_index`` are model inputs.  D3's
        fixed assignment therefore permits one feature transfer and twenty
        exact edge filters.  Stateless functional evaluation also avoids twenty
        checkpoint-module deep copies while preserving module training flags,
        model order, softmax operations, accumulation order, parameter bytes,
        and evaluation semantics.
        """

        data = state.data
        node_count = int(data.num_nodes)
        assignment = state.shard_assignment.detach().cpu()
        if len(assignment) != node_count:
            raise ValueError("D3 shard assignment must contain one entry per node")
        test_mask = data.test_mask.detach().cpu()
        if len(test_mask) != node_count:
            raise ValueError("D3 test mask must contain one entry per node")
        edge_index = data.edge_index.detach().cpu()
        features = data.x.detach().to(self.device)
        frozen_weights = getattr(state, "frozen_optimal_weights", None)
        if frozen_weights is None:
            # Preserve the historical checkpoint/plain/GIF operation order
            # exactly: sum float32 posteriors first, then one scalar divide.
            probabilities = torch.zeros(
                (node_count, int(data.y.detach().cpu().max()) + 1),
                device=self.device,
            )
            for shard_id, model in enumerate(state.shard_models):
                allowed = (assignment == shard_id) | test_mask
                edge_keep = allowed[edge_index[0]] & allowed[edge_index[1]]
                shard_edge_index = edge_index[:, edge_keep].to(self.device)
                with torch.no_grad():
                    probabilities += functional.softmax(
                        self._functional_model_output(model, features, shard_edge_index),
                        dim=1,
                    )
            probabilities /= len(state.shard_models)
        else:
            weights = validate_frozen_weights(
                frozen_weights,
                shard_count=len(state.shard_models),
            )
            expected_weight_digest = getattr(
                state,
                "frozen_optimal_weights_digest",
                None,
            )
            if frozen_weights_digest(weights) != expected_weight_digest:
                raise ValueError("GraphRevoker frozen weights changed after parent initialization")
            posteriors: list[torch.Tensor] = []
            for shard_id, model in enumerate(state.shard_models):
                allowed = (assignment == shard_id) | test_mask
                edge_keep = allowed[edge_index[0]] & allowed[edge_index[1]]
                shard_edge_index = edge_index[:, edge_keep].to(self.device)
                with torch.no_grad():
                    posteriors.append(
                        functional.softmax(
                            self._functional_model_output(
                                model,
                                features,
                                shard_edge_index,
                            ),
                            dim=1,
                        )
                    )
            probabilities = weighted_aggregate(posteriors, weights)
        deleted = getattr(
            data,
            "deleted_mask",
            torch.zeros(node_count, dtype=torch.bool),
        )
        eval_mask = test_mask & ~deleted.detach().cpu()
        probabilities_cpu = probabilities.cpu()
        prediction = probabilities_cpu.argmax(dim=1)
        labels = data.y.detach().cpu()
        accuracy = float((prediction[eval_mask] == labels[eval_mask]).float().mean())
        parameters = torch.cat(
            [flatten_parameters(model) for model in state.shard_models]
        ).numpy()
        output = PredictionOutput(
            probabilities=probabilities_cpu.numpy(),
            parameters=parameters,
            eval_mask=eval_mask.numpy(),
            accuracy=accuracy,
        )
        if output.probabilities.dtype != np.dtype(np.float32):
            raise TypeError("D3 backend probabilities must remain NumPy float32")
        return output

    def ensemble_output(self, state: GraphEraserState) -> PredictionOutput:
        """Run one complete independent fixed-order 20-shard ensemble."""

        output = self._ensemble_output(state)
        if output.probabilities.dtype.name != "float32":
            raise TypeError("D3 backend probabilities must remain NumPy float32")
        return output


class D3CheckpointGraphEraserAdapter(
    D3GraphEraserExecutionMixin,
    CheckpointGraphEraserAdapter,
):
    """Warm-start GraphEraser with fixed D3 partition/output conventions."""

    name = D3_BACKEND_NAME
    backend_version = D3_BACKEND_VERSION
    d3_backend_name = D3_BACKEND_NAME
    d3_backend_version = D3_BACKEND_VERSION
    d3_config_digest = D3_CHECKPOINT_BACKEND.config_digest
    d3_partition_semantics = D3_CHECKPOINT_BACKEND.partition_semantics
    initial_seed_namespace = "grapheraser"
    artifact_representation = "exact-xor-parameter-delta-only"

    config: D3CheckpointGraphEraserConfig

    def _configured_backend_descriptor(self, config: object) -> D3BackendDescriptor:
        return checkpoint_descriptor_for_model_arch(getattr(config, "model_arch", None))

    def __init__(self, config: D3CheckpointGraphEraserConfig) -> None:
        if not isinstance(config, D3CheckpointGraphEraserConfig):
            raise TypeError("D3 adapter requires D3CheckpointGraphEraserConfig")
        self._bind_configured_backend(config)
        super().__init__(config)


__all__ = [
    "D3_BACKEND_NAME",
    "D3_BACKEND_VERSION",
    "D3_SAGE_BACKEND_VERSION",
    "D3CheckpointGraphEraserAdapter",
    "D3CheckpointGraphEraserConfig",
    "D3GraphEraserExecutionMixin",
]
