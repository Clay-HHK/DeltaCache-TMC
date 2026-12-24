"""One-model GIF backend for the pluggable D3 controller."""

from __future__ import annotations

from dataclasses import dataclass

from deltacache.state.backends.gif_backend import GifBackend, GifConfig
from deltacache.state.backends.grapheraser import GraphEraserState

from .backend import D3GraphEraserExecutionMixin
from .capabilities import D3_GIF_BACKEND


D3_GIF_BACKEND_NAME = D3_GIF_BACKEND.name
D3_GIF_BACKEND_VERSION = D3_GIF_BACKEND.version


@dataclass(frozen=True)
class D3GifConfig(GifConfig):
    """Frozen D3 configuration for OpenGU's single-model GIF update."""

    hidden_channels: int = 64
    num_shards: int = 1
    shard_epochs: int = 100
    dropout: float = 0.5
    force_random_split: bool = True
    dataset_split_seed: int = 2024
    damping: float = 0.0
    scale: float = 1_000_000_000.0
    iteration_count: int = 100

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dataset.lower() not in {"cora", "pubmed"}:
            raise ValueError("GIF D3 supports only the frozen Cora and PubMed datasets")
        expected = {
            "hidden_channels": 64,
            "num_shards": 1,
            "shard_epochs": 100,
            "dropout": 0.5,
            "force_random_split": True,
            "dataset_split_seed": 2024,
            "damping": 0.0,
            "scale": 1_000_000_000.0,
            "iteration_count": 100,
        }
        for field_name, expected_value in expected.items():
            if getattr(self, field_name) != expected_value:
                raise ValueError(
                    f"GIF D3 {field_name} is frozen to {expected_value!r}"
                )


class D3GifAdapter(D3GraphEraserExecutionMixin, GifBackend):
    """OpenGU GIF update inside the common D3 exact-output shell."""

    name = D3_GIF_BACKEND_NAME
    backend_version = D3_GIF_BACKEND_VERSION
    d3_backend_name = D3_GIF_BACKEND_NAME
    d3_backend_version = D3_GIF_BACKEND_VERSION
    d3_config_digest = D3_GIF_BACKEND.config_digest
    d3_partition_semantics = D3_GIF_BACKEND.partition_semantics
    initial_seed_namespace = "gif"
    artifact_representation = "exact-xor-parameter-delta-only"

    config: D3GifConfig

    def __init__(self, config: D3GifConfig) -> None:
        if not isinstance(config, D3GifConfig):
            raise TypeError("GIF D3 adapter requires D3GifConfig")
        super().__init__(config)

    def _partition(self, data: object):
        return GifBackend._partition(self, data)

    def owner_shard(self, state: GraphEraserState, target_node: int) -> int:
        return GifBackend.owner_shard(self, state, target_node)


__all__ = [
    "D3_GIF_BACKEND_NAME",
    "D3_GIF_BACKEND_VERSION",
    "D3GifAdapter",
    "D3GifConfig",
]
