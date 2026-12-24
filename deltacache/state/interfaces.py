"""Backend and policy interfaces for the future state-validity runner.

The protocols deliberately describe behavior without providing a concrete
implementation.  Inputs must be treated as immutable snapshots: fresh and
cached transitions are evaluated from clones of the same current state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Generic, Protocol, TypeVar, runtime_checkable

from .contracts import (
    ArtifactDescriptor,
    DeletionRequest,
    DependencyCertificate,
    ServiceStateId,
    ValidityDecision,
)

StateT = TypeVar("StateT")
ArtifactT = TypeVar("ArtifactT")
OutputT = TypeVar("OutputT")
MetricOutputT = TypeVar("MetricOutputT", contravariant=True)


@dataclass(frozen=True)
class TransitionProfile:
    """Optional phase-level latency accounting for Q-Plan transitions.

    Existing backends may continue returning transitions without a profile.
    Q-Plan runners use this record to keep compilation, transfer, inference,
    aggregation, commit, synchronization, and replanning costs explicit.
    """

    setup_ms: float = 0.0
    update_ms: float = 0.0
    encode_ms: float = 0.0
    deserialize_ms: float = 0.0
    h2d_ms: float = 0.0
    owner_inference_ms: float = 0.0
    full_inference_ms: float = 0.0
    aggregate_ms: float = 0.0
    commit_ms: float = 0.0
    sync_ms: float = 0.0
    replan_ms: float = 0.0

    def __post_init__(self) -> None:
        values = tuple(getattr(self, field.name) for field in fields(self))
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("transition profile latencies must be finite and non-negative")

    @property
    def stage_total_ms(self) -> float:
        """Return the explicitly attributed phase time."""

        return sum(getattr(self, field.name) for field in fields(self))


@dataclass(frozen=True)
class ArtifactEnvelope(Generic[ArtifactT]):
    """Typed backend payload paired with common artifact metadata."""

    descriptor: ArtifactDescriptor
    payload: ArtifactT


@dataclass(frozen=True)
class BackendTransition(Generic[StateT, OutputT]):
    """Output and next state returned by one deletion transition."""

    output: OutputT
    next_state: StateT
    latency_ms: float
    profile: TransitionProfile | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        if self.profile is not None and not isinstance(self.profile, TransitionProfile):
            raise TypeError("profile must be a TransitionProfile or None")


@runtime_checkable
class BackendAdapter(Protocol[StateT, ArtifactT, OutputT]):
    """Contract implemented separately for each unlearning backend."""

    name: str

    def state_id(self, state: StateT) -> ServiceStateId:
        """Describe graph, model, deletion-history, and backend versions."""

    def clone_state(self, state: StateT) -> StateT:
        """Return an isolated state for paired cached/fresh evaluation."""

    def dependency_certificate(
        self,
        state: StateT,
        request: DeletionRequest,
        artifact: ArtifactEnvelope[ArtifactT],
    ) -> DependencyCertificate:
        """Check deterministic dependency versions without inspecting fresh output."""

    def build_artifact(
        self, state: StateT, request: DeletionRequest
    ) -> ArtifactEnvelope[ArtifactT]:
        """Build one target-specific artifact without mutating ``state``."""

    def apply_artifact(
        self,
        state: StateT,
        request: DeletionRequest,
        artifact: ArtifactEnvelope[ArtifactT],
    ) -> BackendTransition[StateT, OutputT]:
        """Apply a versioned artifact to a clone of the current state."""

    def fresh_unlearn(
        self,
        state: StateT,
        request: DeletionRequest,
    ) -> BackendTransition[StateT, OutputT]:
        """Run the same backend freshly from a clone of the current state."""


@runtime_checkable
class ValidityPolicy(Protocol):
    """Online validity policy that cannot inspect oracle outputs."""

    name: str

    def decide(
        self, artifact: ArtifactDescriptor, current_state: ServiceStateId
    ) -> ValidityDecision:
        """Predict whether an available artifact remains valid."""


@runtime_checkable
class FidelityMetric(Protocol[MetricOutputT]):
    """Distance metric used to compare cached and fresh backend outputs."""

    name: str

    def distance(self, cached_output: MetricOutputT, fresh_output: MetricOutputT) -> float:
        """Return a finite, non-negative cache-consistency distance."""
