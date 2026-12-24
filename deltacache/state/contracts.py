"""Immutable records shared by state-validity experiments.

The records in this module make three semantic boundaries explicit:

1. an artifact is built against a versioned service state;
2. a deletion target appears once in the main experimental stream;
3. artifact validity is labelled only against a fresh run of the same backend.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum


class ReferenceKind(str, Enum):
    """Reference used for a fidelity comparison."""

    FRESH_SAME_BACKEND = "fresh_same_backend"
    CUMULATIVE_RETRAIN = "cumulative_retrain"
    HEURISTIC_PROXY = "heuristic_proxy"


class CertificateStatus(str, Enum):
    """Backend dependency compatibility at the current service state."""

    VALID = "valid"
    INVALID = "invalid"
    UNKNOWN = "unknown"


def _require_name(value: str, field_name: str) -> None:
    if not str(value).strip():
        raise ValueError(f"{field_name} must be non-empty")


@dataclass(frozen=True)
class ServiceStateId:
    """Serializable identity of the state against which work is evaluated."""

    dataset: str
    backend: str
    stream_id: str
    step: int
    graph_version: int
    model_version: int
    deleted_nodes: tuple[int, ...] = ()
    dependency_versions: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _require_name(self.dataset, "dataset")
        _require_name(self.backend, "backend")
        _require_name(self.stream_id, "stream_id")
        if min(self.step, self.graph_version, self.model_version) < 0:
            raise ValueError("state step and versions must be non-negative")
        if any(node < 0 for node in self.deleted_nodes):
            raise ValueError("deleted node ids must be non-negative")
        if len(set(self.deleted_nodes)) != len(self.deleted_nodes):
            raise ValueError("deleted_nodes must not contain duplicates")
        if self.deleted_nodes != tuple(sorted(self.deleted_nodes)):
            raise ValueError("deleted_nodes must be sorted for stable state identity")
        dependency_names = [name for name, _ in self.dependency_versions]
        if any(not name.strip() for name in dependency_names):
            raise ValueError("dependency version names must be non-empty")
        if len(set(dependency_names)) != len(dependency_names):
            raise ValueError("dependency version names must be unique")
        if any(version < 0 for _, version in self.dependency_versions):
            raise ValueError("dependency versions must be non-negative")
        if tuple(sorted(self.dependency_versions)) != self.dependency_versions:
            raise ValueError("dependency_versions must be sorted by name")

    @property
    def fingerprint(self) -> str:
        """Stable content hash used in artifact and trace records."""

        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DeletionRequest:
    """A target's first legal arrival in a deletion stream."""

    request_id: str
    step: int
    target_node: int

    def __post_init__(self) -> None:
        _require_name(self.request_id, "request_id")
        if self.step < 0:
            raise ValueError("request step must be non-negative")
        if self.target_node < 0:
            raise ValueError("target_node must be non-negative")


@dataclass(frozen=True)
class ArtifactDescriptor:
    """Metadata for a backend-specific payload built at an earlier state."""

    artifact_id: str
    backend: str
    target_node: int
    built_step: int
    built_state_fingerprint: str
    payload_bytes: int
    backend_version: str = "v1"
    model_fingerprint: str = "unspecified"
    parameter_layout_fingerprint: str = "unspecified"
    representation: str = "raw"
    dependency_signature: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_name(self.artifact_id, "artifact_id")
        _require_name(self.backend, "backend")
        _require_name(self.built_state_fingerprint, "built_state_fingerprint")
        _require_name(self.backend_version, "backend_version")
        _require_name(self.model_fingerprint, "model_fingerprint")
        _require_name(self.parameter_layout_fingerprint, "parameter_layout_fingerprint")
        _require_name(self.representation, "representation")
        if self.target_node < 0 or self.built_step < 0:
            raise ValueError("artifact target and built_step must be non-negative")
        if self.payload_bytes < 0:
            raise ValueError("payload_bytes must be non-negative")
        if len(set(self.dependency_signature)) != len(self.dependency_signature):
            raise ValueError("dependency_signature must not contain duplicates")


@dataclass(frozen=True)
class DependencyCertificate:
    """Deterministic backend dependency check, not an output-fidelity claim."""

    status: CertificateStatus
    policy_name: str
    reason: str
    checked_dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.status, CertificateStatus):
            raise TypeError("status must be a CertificateStatus")
        _require_name(self.policy_name, "policy_name")
        _require_name(self.reason, "reason")


@dataclass(frozen=True)
class ValidityDecision:
    """Online decision made without looking at fresh-oracle outputs."""

    policy_name: str
    predicted_valid: bool
    score: float | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        _require_name(self.policy_name, "policy_name")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("validity score must be finite when provided")


@dataclass(frozen=True)
class FidelityMeasurement:
    """Distance between one candidate output and an explicit reference."""

    metric_name: str
    distance: float
    threshold: float
    reference_kind: ReferenceKind

    def __post_init__(self) -> None:
        _require_name(self.metric_name, "metric_name")
        if not isinstance(self.reference_kind, ReferenceKind):
            raise TypeError("reference_kind must be a ReferenceKind")
        if not math.isfinite(self.distance) or self.distance < 0:
            raise ValueError("fidelity distance must be finite and non-negative")
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("fidelity threshold must be finite and non-negative")

    @property
    def artifact_is_valid(self) -> bool:
        """Return the independent artifact-validity label.

        A heuristic proxy may be logged as a feature or detector output, but it
        cannot define the artifact-validity gold label.
        """

        if self.reference_kind is not ReferenceKind.FRESH_SAME_BACKEND:
            raise ValueError("artifact validity requires a fresh_same_backend reference")
        return self.distance <= self.threshold

    def is_false_safe(self, decision: ValidityDecision) -> bool:
        """Whether a policy served an artifact that the independent oracle rejects."""

        return decision.predicted_valid and not self.artifact_is_valid
