"""Explicit capability and identity boundary for pluggable D3 graph backends."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Protocol, runtime_checkable

import torch

from deltacache.state.backends.grapheraser import GraphEraserState
from deltacache.state.contracts import DeletionRequest
from deltacache.state.interfaces import BackendTransition
from deltacache.state.outputs import PredictionOutput


D3_FIXED_PARTITION_SEMANTICS = "sorted-train-randperm2024-tensor-split-nonempty/v1"


@dataclass(frozen=True)
class D3BackendDescriptor:
    """Identity and frozen configuration binding for one admitted D3 backend."""

    name: str
    version: str
    config_digest: str
    shard_count: int
    partition_semantics: str = D3_FIXED_PARTITION_SEMANTICS

    def __post_init__(self) -> None:
        if self.shard_count <= 0:
            raise ValueError("D3 backend shard_count must be positive")

    @property
    def identity(self) -> tuple[str, str]:
        return self.name, self.version


D3_CHECKPOINT_BACKEND = D3BackendDescriptor(
    name="checkpoint_grapheraser_d3_fixed_partition",
    version="fixed-split2024-fixed-partition2024-warm-start-grapheraser-e20-v1",
    config_digest="d1868af9862cf62e56c68521fe254c3e1c2fdcd9d52c1f92edca83fb1d02781a",
    shard_count=20,
)
D3_CHECKPOINT_SAGE_BACKEND = D3BackendDescriptor(
    name="checkpoint_grapheraser_d3_fixed_partition",
    version="fixed-split2024-fixed-partition2024-warm-start-grapheraser-e20-sage-v1",
    config_digest="4fccee61d49b64bdb508f97cc4a3b7b74d304c81448764ab79fe66d00541456e",
    shard_count=20,
)
D3_PLAIN_BACKEND = D3BackendDescriptor(
    name="deltacache-d3-plain-grapheraser",
    version="fixed-split2024-fixed-partition2024-cold-retrain-grapheraser-e100-v1",
    config_digest="fbd837300401623120746e37926ace70cff313a821799d1befa3e9c74a6158f0",
    shard_count=20,
)
# Explicit sensitivity identities; the 20-slot identity is unchanged.
# Both active and physical model counts are exact for these new configurations.
D3_PLAIN_SENSITIVITY_BACKENDS = tuple(
    D3BackendDescriptor(
        name="deltacache-d3-plain-grapheraser-shard-sensitivity",
        version=f"{D3_PLAIN_BACKEND.version}-s{count}",
        config_digest=hashlib.sha256(
            f"plain-shard-sensitivity/v1|{D3_PLAIN_BACKEND.config_digest}|active={count}|physical={count}".encode()
        ).hexdigest(),
        shard_count=count,
    )
    for count in (10, 40)
)
# Cold-retrain GraphSAGE on the plain rule.
D3_PLAIN_SAGE_BACKEND = D3BackendDescriptor(
    name="deltacache-d3-plain-grapheraser-sage",
    version=f"{D3_PLAIN_BACKEND.version}-sage",
    config_digest=hashlib.sha256(f"plain-sage/v1|{D3_PLAIN_BACKEND.config_digest}|model_arch=sage".encode()).hexdigest(),
    shard_count=20,
)
D3_GIF_BACKEND = D3BackendDescriptor(
    name="deltacache-d3-gif",
    version="1.0.0",
    config_digest="b7a9619ec7bf533a743c85630eb140530db564715b4a366d044cb0e39d17ecf8",
    shard_count=1,
    partition_semantics="single-model-all-train-owner-zero/v1",
)
D3_GRAPHREVOKER_BACKEND = D3BackendDescriptor(
    name="deltacache-d3-graphrevoker",
    version="1.0.0",
    config_digest="39d00227cc211bcdd810af44d78ea3dbee1c3a28f4cda790d554f4f98c16518c",
    shard_count=20,
    partition_semantics="parent-frozen-gpa20-capacity-capped-nonempty/v1",
)

_SUPPORTED_DESCRIPTORS = {
    descriptor.identity: descriptor
    for descriptor in (
        D3_CHECKPOINT_BACKEND,
        D3_CHECKPOINT_SAGE_BACKEND,
        D3_PLAIN_BACKEND,
        *D3_PLAIN_SENSITIVITY_BACKENDS,
        D3_PLAIN_SAGE_BACKEND,
        D3_GIF_BACKEND,
        D3_GRAPHREVOKER_BACKEND,
    )
}


def plain_descriptor_for_shard_count(count: int) -> D3BackendDescriptor:
    """Admit only the planned 10/20/40 configurations, not arbitrary identities."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("Plain sensitivity shard count must be an integer")
    for descriptor in (D3_PLAIN_BACKEND, *D3_PLAIN_SENSITIVITY_BACKENDS):
        if descriptor.shard_count == count:
            return descriptor
    raise ValueError("Plain sensitivity supports only 10, 20 or 40 shards")


@runtime_checkable
class D3GraphBackend(Protocol):
    """The structural surface consumed by D3 and its matched-Fresh oracle."""

    d3_backend_name: str
    d3_backend_version: str
    d3_config_digest: str
    d3_partition_semantics: str
    device: torch.device

    def initial_state(self) -> GraphEraserState: ...

    def clone_state(self, state: GraphEraserState) -> GraphEraserState: ...

    def owner_shard(self, state: GraphEraserState, target_node: int) -> int: ...

    def retrain_owner(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ) -> tuple[int, torch.nn.Module, object]: ...

    def ensemble_output(self, state: GraphEraserState) -> PredictionOutput: ...

    def fresh_unlearn(
        self,
        state: GraphEraserState,
        request: DeletionRequest,
    ) -> BackendTransition: ...

    def _partition(self, data: object) -> torch.Tensor: ...


def descriptor_for_identity(name: str, version: str) -> D3BackendDescriptor:
    """Resolve only frozen identities; unknown pairs always fail closed."""

    try:
        return _SUPPORTED_DESCRIPTORS[(name, version)]
    except KeyError as error:
        raise ValueError(f"unsupported D3 backend identity: {name!r}@{version!r}") from error


def checkpoint_descriptor_for_model_arch(model_arch: str) -> D3BackendDescriptor:
    """Resolve the checkpoint identity without changing the GCN default."""

    descriptors = {
        "gcn": D3_CHECKPOINT_BACKEND,
        "sage": D3_CHECKPOINT_SAGE_BACKEND,
    }
    try:
        return descriptors[model_arch]
    except KeyError as error:
        raise ValueError(
            f"unsupported checkpoint model architecture: {model_arch!r}"
        ) from error


def validate_d3_backend(backend: object) -> D3BackendDescriptor:
    """Validate both the structural protocol and its frozen descriptor values."""

    if not isinstance(backend, D3GraphBackend):
        raise TypeError("D3 backend does not implement the required graph capability protocol")
    descriptor = descriptor_for_identity(
        backend.d3_backend_name,
        backend.d3_backend_version,
    )
    if backend.d3_config_digest != descriptor.config_digest:
        raise TypeError("D3 backend config digest does not match its registered identity")
    if backend.d3_partition_semantics != descriptor.partition_semantics:
        raise TypeError("D3 backend does not expose the frozen partition semantics")
    return descriptor


__all__ = [
    "D3BackendDescriptor",
    "D3GraphBackend",
    "D3_CHECKPOINT_BACKEND",
    "D3_CHECKPOINT_SAGE_BACKEND",
    "D3_PLAIN_SAGE_BACKEND",
    "D3_FIXED_PARTITION_SEMANTICS",
    "D3_GIF_BACKEND",
    "D3_GRAPHREVOKER_BACKEND",
    "D3_PLAIN_BACKEND",
    "D3_PLAIN_SENSITIVITY_BACKENDS",
    "plain_descriptor_for_shard_count",
    "checkpoint_descriptor_for_model_arch",
    "descriptor_for_identity",
    "validate_d3_backend",
]
