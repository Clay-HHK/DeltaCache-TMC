"""Plain cold-retrain GraphEraser backend for the pluggable D3 controller."""

from __future__ import annotations

from dataclasses import dataclass

from deltacache.state.backends.grapheraser import (
    GraphEraserAdapter,
    GraphEraserConfig,
)

from .backend import D3GraphEraserExecutionMixin
from .capabilities import D3_PLAIN_BACKEND


D3_PLAIN_BACKEND_NAME = D3_PLAIN_BACKEND.name
D3_PLAIN_BACKEND_VERSION = D3_PLAIN_BACKEND.version


@dataclass(frozen=True)
class D3PlainGraphEraserConfig(GraphEraserConfig):
    """Frozen D3 shell around the vendored plain cold-retrain semantics."""

    hidden_channels: int = 64
    num_shards: int = 20
    shard_epochs: int = 100
    dropout: float = 0.5
    force_random_split: bool = True
    dataset_split_seed: int = 2024
    partition_seed: int = 2024

    def __post_init__(self) -> None:
        if self.dataset.lower() not in {"cora", "pubmed"}:
            raise ValueError("plain D3 supports only the frozen Cora and PubMed datasets")
        expected = {
            "hidden_channels": 64,
            "num_shards": 20,
            "shard_epochs": 100,
            "dropout": 0.5,
            "force_random_split": True,
            "dataset_split_seed": 2024,
            "partition_seed": 2024,
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ValueError(
                    f"plain D3 {field_name} is frozen to {expected_value!r}"
                )


class D3PlainGraphEraserAdapter(
    D3GraphEraserExecutionMixin,
    GraphEraserAdapter,
):
    """Cold-retrain owner shards using the vendored plain GraphEraser rule.

    ``GraphEraserAdapter._retrain_target`` performs a fresh initialization and
    full ``shard_epochs`` training with
    ``stable_seed(state.seed, initial_seed_namespace, shard_id)``. This class
    deliberately does not override that rule.
    """

    name = D3_PLAIN_BACKEND_NAME
    backend_version = D3_PLAIN_BACKEND_VERSION
    d3_backend_name = D3_PLAIN_BACKEND_NAME
    d3_backend_version = D3_PLAIN_BACKEND_VERSION
    d3_config_digest = D3_PLAIN_BACKEND.config_digest
    d3_partition_semantics = D3_PLAIN_BACKEND.partition_semantics
    initial_seed_namespace = "grapheraser"
    artifact_representation = "exact-xor-parameter-delta-only"

    config: D3PlainGraphEraserConfig

    def __init__(self, config: D3PlainGraphEraserConfig) -> None:
        if not isinstance(config, D3PlainGraphEraserConfig):
            raise TypeError("plain D3 adapter requires D3PlainGraphEraserConfig")
        super().__init__(config)


__all__ = [
    "D3_PLAIN_BACKEND_NAME",
    "D3_PLAIN_BACKEND_VERSION",
    "D3PlainGraphEraserAdapter",
    "D3PlainGraphEraserConfig",
]
