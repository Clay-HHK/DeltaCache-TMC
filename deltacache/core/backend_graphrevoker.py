"""GraphRevoker GPA + frozen-optimal backend for DeltaCache D3."""

from __future__ import annotations

from dataclasses import dataclass

from deltacache.state.backends.graphrevoker_backend import (
    GraphRevokerBackend,
    GraphRevokerConfig,
)

from .backend import D3GraphEraserExecutionMixin
from .capabilities import D3_GRAPHREVOKER_BACKEND


D3_GRAPHREVOKER_BACKEND_NAME = D3_GRAPHREVOKER_BACKEND.name
D3_GRAPHREVOKER_BACKEND_VERSION = D3_GRAPHREVOKER_BACKEND.version


@dataclass(frozen=True)
class D3GraphRevokerConfig(GraphRevokerConfig):
    """Frozen D3 identity for GraphRevoker's extracted method mathematics."""

    hidden_channels: int = 64
    num_shards: int = 20
    shard_epochs: int = 100
    dropout: float = 0.5
    force_random_split: bool = True
    dataset_split_seed: int = 2024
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
        super().__post_init__()
        if self.dataset.lower() not in {"cora", "pubmed"}:
            raise ValueError(
                "GraphRevoker D3 supports only frozen Cora and PubMed datasets"
            )
        expected = {
            "hidden_channels": 64,
            "num_shards": 20,
            "shard_epochs": 100,
            "dropout": 0.5,
            "force_random_split": True,
            "dataset_split_seed": 2024,
            "partition_seed": 2024,
            "embedding_epochs": 100,
            "gpa_epochs": 10,
            "gpa_hidden_channels": 256,
            "gpa_learning_rate": 1e-3,
            "gpa_weight_decay": 1e-5,
            "shard_size_delta": 0.005,
            "optimal_epochs": 20,
            "optimal_learning_rate": 1e-3,
            "optimal_sample_limit": 1000,
            "model_arch": "gcn",
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ValueError(
                    f"GraphRevoker D3 {field_name} is frozen to {expected_value!r}"
                )


class D3GraphRevokerAdapter(D3GraphEraserExecutionMixin, GraphRevokerBackend):
    """GraphRevoker owner-local cold retraining in D3's exact delta shell."""

    name = D3_GRAPHREVOKER_BACKEND_NAME
    backend_version = D3_GRAPHREVOKER_BACKEND_VERSION
    d3_backend_name = D3_GRAPHREVOKER_BACKEND_NAME
    d3_backend_version = D3_GRAPHREVOKER_BACKEND_VERSION
    d3_config_digest = D3_GRAPHREVOKER_BACKEND.config_digest
    d3_partition_semantics = D3_GRAPHREVOKER_BACKEND.partition_semantics
    initial_seed_namespace = "graphrevoker"
    artifact_representation = "exact-xor-parameter-delta-only"

    config: D3GraphRevokerConfig

    def __init__(self, config: D3GraphRevokerConfig) -> None:
        if not isinstance(config, D3GraphRevokerConfig):
            raise TypeError("GraphRevoker D3 adapter requires D3GraphRevokerConfig")
        self._bind_configured_backend(config)
        super().__init__(config)

    def _partition(self, data: object):
        """Select the backend-owned GPA parent assignment, not D3's legacy split."""

        return GraphRevokerBackend._partition(self, data)


__all__ = [
    "D3_GRAPHREVOKER_BACKEND_NAME",
    "D3_GRAPHREVOKER_BACKEND_VERSION",
    "D3GraphRevokerAdapter",
    "D3GraphRevokerConfig",
]
