"""Graph-aware additive-overlay DeltaCache service for the frozen D3 backend."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property

import numpy as np
import torch

from deltacache.state.backends.grapheraser import (
    GraphEraserState,
    advance_shard_history,
    exact_shard_data,
    normalized_shard_history,
)
from deltacache.state.contracts import DeletionRequest
from deltacache.state.graph_ops import delete_node
from deltacache.state.outputs import PredictionOutput

from .capabilities import (
    D3GraphBackend,
    D3_CHECKPOINT_BACKEND,
    descriptor_for_identity,
    validate_d3_backend,
)
from .canonical import (
    D3CanonicalError,
    D3DeltaHeader,
    D3NonFiniteCompositionError,
    D3ParameterDelta,
    DecodedParameterDelta,
    affected_digest,
    canonical_affected_nodes,
    compose_parameter_delta,
    decode_parameter_delta,
    deleted_train_mask_digest,
    deletion_order_digest,
    encode_base_models,
    model_fingerprint,
    immutable_float32_payload_digest,
    parameter_delta_from_models,
    parent_structure_digest,
    probability_output_sha256,
    represented_state_root,
    route_history_digest,
    selected_node_sha256,
    tensor_layout_digest,
)
from .canonical import partition_digest as canonical_partition_digest
D3_CONFIG_DIGEST = D3_CHECKPOINT_BACKEND.config_digest


def _immutable_backend_payload(state: GraphEraserState) -> torch.Tensor | None:
    """Return optional parent-only backend state without importing its concrete type."""

    payload = getattr(state, "frozen_optimal_weights", None)
    if payload is not None and not isinstance(payload, torch.Tensor):
        raise TypeError("D3 immutable backend payload must be a tensor")
    return payload


def backend_parent_structure_digest(state: GraphEraserState) -> str:
    """Canonical assignment plus optional backend-supplied immutable payload."""

    payload = _immutable_backend_payload(state)
    if payload is None:
        # Keep the historical module-level observation/monkeypatch point used
        # by the frozen checkpoint mutation-guard tests.
        return canonical_partition_digest(state.shard_assignment)
    return parent_structure_digest(state.shard_assignment, payload)


class D3ProtocolError(RuntimeError):
    """Fail-closed protocol error; this is never an ordinary Fresh fallback."""


class D3CandidateRejected(RuntimeError):
    """A validly encoded candidate was not reusable at the current state."""

    def __init__(self, check: D3DependencyCheck) -> None:
        self.check = check
        super().__init__(f"candidate is {check.verdict.value}: {check.reason}")


class D3ForcedCandidateUnsafe(RuntimeError):
    """Offline-only stale XOR composition produced a non-finite model."""


class DependencyVerdict(str, Enum):
    VALID = "VALID"
    INVALID = "INVALID"
    UNKNOWN = "UNKNOWN"


class BatchDisposition(str, Enum):
    ELIGIBLE_CANDIDATE = "ELIGIBLE_CANDIDATE"
    DIRECT_FRESH = "DIRECT_FRESH"


class CommitRoute(str, Enum):
    CANDIDATE = "CANDIDATE"
    FRESH_DIRECT = "FRESH_DIRECT"
    FRESH_INVALID = "FRESH_INVALID"
    FRESH_UNKNOWN = "FRESH_UNKNOWN"
    FRESH_ORACLE = "FRESH_ORACLE"


@dataclass(frozen=True)
class D3DependencyCheck:
    verdict: DependencyVerdict
    reason: str


@dataclass(frozen=True)
class _D3ResolvedCandidate:
    """One internally verified candidate context for a single commit.

    Resolution used to rebuild the logical overlay view for static checks,
    rebuild it again for dynamic checks, and rebuild it a third time for the
    commit.  Keeping the exact verified view private to one synchronous route
    removes that repeated materialization without exposing a reusable trust
    token to callers.
    """

    check: D3DependencyCheck
    current: GraphEraserState
    decoded: DecodedParameterDelta
    delta_sha256: str
    request_id: str
    state_root: str


@dataclass(frozen=True)
class D3PlannedRequest:
    index: int
    request: DeletionRequest
    owner_shard: int
    disposition: BatchDisposition


@dataclass(frozen=True)
class D3BatchPlan:
    batch_start_step: int
    requests: tuple[D3PlannedRequest, ...]


@dataclass(frozen=True)
class D3OverlayEntry:
    request_id: str
    target_node: int
    build_step: int
    owner_shard: int
    delta: D3ParameterDelta

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("overlay request_id must be non-empty")
        if min(self.target_node, self.build_step, self.owner_shard) < 0:
            raise ValueError("overlay target, step, and owner must be non-negative")
        decoded = decode_parameter_delta(self.delta)
        if (
            decoded.header.target_node != self.target_node
            or decoded.header.build_step != self.build_step
            or decoded.header.owner_shard != self.owner_shard
        ):
            raise ValueError("overlay metadata does not bind its delta header")


@dataclass(frozen=True)
class D3FoldedStateExport:
    represented_state: Mapping[str, object]
    state_root: str
    base_models_payload: bytes
    base_models_sha256: str


@dataclass(frozen=True)
class D3QueryResult:
    node_ids: np.ndarray
    probabilities: np.ndarray
    selected_node_sha256: str
    output_sha256: str

    def __post_init__(self) -> None:
        if self.node_ids.dtype != np.dtype(np.int64) or self.node_ids.shape != (32,):
            raise ValueError("D3 query must return exactly 32 int64 node ids")
        if self.probabilities.dtype != np.dtype(np.float32):
            raise TypeError("D3 query probabilities must remain float32")
        if self.probabilities.ndim != 2 or self.probabilities.shape[0] != 32:
            raise ValueError("D3 query probabilities must have shape (32,C)")


@dataclass
class D3QueryCache:
    """Volatile exact query materialization bound to one represented state.

    The cached array is deliberately excluded from the canonical checkpoint:
    it is a derived, restart-rebuildable serving cache rather than scientific
    state.  Its resident bytes are nevertheless charged by the experiment
    runner.  Stored arrays are copied and made read-only so state clones may
    safely share the materialization without aliasing writable scientific
    outputs.
    """

    state_root: str | None = None
    probabilities: np.ndarray | None = None
    probabilities_sha256: str | None = None

    @property
    def resident_bytes(self) -> int:
        if self.probabilities is None:
            return 0
        # Charge the probability tensor plus the two raw SHA256 bindings.
        return int(self.probabilities.nbytes) + 64

    def lookup(self, state_root: str) -> np.ndarray | None:
        if self.state_root is None:
            if self.probabilities is not None or self.probabilities_sha256 is not None:
                raise D3ProtocolError("unbound query cache contains materialized bytes")
            return None
        if self.state_root != state_root:
            raise D3ProtocolError("query cache is bound to a different represented state")
        if self.probabilities is None:
            raise D3ProtocolError("bound query cache is missing probabilities")
        if self.probabilities_sha256 != probability_output_sha256(self.probabilities):
            raise D3ProtocolError("query cache probability digest mismatch")
        return self.probabilities

    def store(self, state_root: str, probabilities: np.ndarray) -> np.ndarray:
        value = np.asarray(probabilities)
        if value.dtype != np.dtype(np.float32) or value.ndim != 2:
            raise D3ProtocolError("query cache accepts only rank-two float32 probabilities")
        if not np.isfinite(value).all():
            raise D3ProtocolError("query cache probabilities must be finite")
        if self.state_root is not None:
            existing = self.lookup(state_root)
            assert existing is not None
            if not np.array_equal(existing, value):
                raise D3ProtocolError("query cache refill differs from its sealed value")
            return existing
        stored = np.ascontiguousarray(value).copy()
        stored.flags.writeable = False
        self.state_root = state_root
        self.probabilities = stored
        self.probabilities_sha256 = probability_output_sha256(stored)
        return stored

    def materialize_transient(
        self,
        probabilities: np.ndarray,
        *,
        expected_rows: int,
    ) -> np.ndarray:
        """Own exact bytes for one synchronous consumer without cache admission.

        A consuming cache miss has no later cache reader: admitting the backend
        output would copy and hash it, immediately rehash it in ``consume``, and
        then clear every binding.  This path retains the exact independent copy
        and all dtype/shape/finite checks, but never exposes it through cache
        state.  An already populated cache still follows authenticated
        state-root/digest consumption and remains available after any failure.
        """

        if self.state_root is not None:
            raise D3ProtocolError("transient materialization requires an empty query cache")
        if self.probabilities is not None or self.probabilities_sha256 is not None:
            raise D3ProtocolError("unbound query cache contains materialized bytes")
        value = np.asarray(probabilities)
        if value.dtype != np.dtype(np.float32) or value.ndim != 2:
            raise D3ProtocolError("query cache accepts only rank-two float32 probabilities")
        if value.shape[0] != expected_rows:
            raise D3ProtocolError(
                "query cache row count differs from the represented graph"
            )
        if not np.isfinite(value).all():
            raise D3ProtocolError("query cache probabilities must be finite")
        transient = np.ascontiguousarray(value).copy()
        transient.flags.writeable = False
        return transient

    def consume(
        self,
        state_root: str,
        *,
        expected_rows: int | None = None,
    ) -> np.ndarray | None:
        """Authenticate and atomically release one exact materialization.

        The returned read-only array remains alive for the caller's current
        query operation, but the cache no longer owns it.  Every binding and
        content check happens before any cache field is cleared, so corrupted
        materialization remains available for protocol-failure inspection.
        """

        value = self.lookup(state_root)
        if value is None:
            return None
        if expected_rows is not None and value.shape[0] != expected_rows:
            raise D3ProtocolError(
                "query cache row count differs from the represented graph"
            )
        self.state_root = None
        self.probabilities = None
        self.probabilities_sha256 = None
        return value


@dataclass(frozen=True)
class D3BaseIdentity:
    """Memoized identity for one immutable checkpoint-model object tuple."""

    model_object_ids: tuple[int, ...]
    model_tensor_versions: tuple[tuple[int, ...], ...]
    model_fingerprints: tuple[str, ...]
    partition_object_id: int
    partition_tensor_version: int
    partition_digest: str
    immutable_payload_object_id: int | None
    immutable_payload_tensor_version: int | None
    immutable_payload_digest: str | None

    @classmethod
    def build(
        cls,
        models: Sequence[torch.nn.Module],
        assignment: torch.Tensor,
        partition_digest: str,
        immutable_payload: torch.Tensor | None = None,
    ) -> D3BaseIdentity:
        return cls(
            model_object_ids=tuple(id(model) for model in models),
            model_tensor_versions=tuple(
                tuple(
                    int(tensor._version)
                    for _, tensor in sorted(model.state_dict().items())
                )
                for model in models
            ),
            model_fingerprints=tuple(model_fingerprint(model) for model in models),
            partition_object_id=id(assignment),
            partition_tensor_version=int(assignment._version),
            partition_digest=partition_digest,
            immutable_payload_object_id=(
                None if immutable_payload is None else id(immutable_payload)
            ),
            immutable_payload_tensor_version=(
                None if immutable_payload is None else int(immutable_payload._version)
            ),
            immutable_payload_digest=(
                None
                if immutable_payload is None
                else immutable_float32_payload_digest(immutable_payload)
            ),
        )

    def binds(
        self,
        models: Sequence[torch.nn.Module],
        assignment: torch.Tensor,
        immutable_payload: torch.Tensor | None = None,
    ) -> bool:
        return (
            self.model_object_ids == tuple(id(model) for model in models)
            and self.model_tensor_versions
            == tuple(
                tuple(
                    int(tensor._version)
                    for _, tensor in sorted(model.state_dict().items())
                )
                for model in models
            )
            and self.partition_object_id == id(assignment)
            and self.partition_tensor_version == int(assignment._version)
            and self.immutable_payload_object_id
            == (None if immutable_payload is None else id(immutable_payload))
            and self.immutable_payload_tensor_version
            == (None if immutable_payload is None else int(immutable_payload._version))
        )


@dataclass(frozen=True)
class D3CacheTransition:
    output: PredictionOutput
    next_state: D3DeltaCacheState
    route: CommitRoute
    dependency_verdict: DependencyVerdict | None
    admitted: bool
    transition_delta: D3ParameterDelta
    fresh_reference_output: PredictionOutput | None = None


@dataclass(frozen=True)
class D3DeltaCacheState:
    """A checkpoint base plus at most four globally ordered transition deltas."""

    base_state: GraphEraserState
    overlays: tuple[D3OverlayEntry, ...]
    checkpoint_generation: int
    committed_deletions: tuple[int, ...]
    route_history: tuple[str, ...]
    config_digest: str
    dataset_sha256: str
    partition_digest: str
    tensor_layout_digest: str
    backend_name: str = D3_CHECKPOINT_BACKEND.name
    backend_version: str = D3_CHECKPOINT_BACKEND.version
    base_identity: D3BaseIdentity | None = field(default=None, compare=False, repr=False)
    query_cache: D3QueryCache = field(default_factory=D3QueryCache, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.checkpoint_generation < 0:
            raise ValueError("checkpoint_generation must be non-negative")
        descriptor = descriptor_for_identity(self.backend_name, self.backend_version)
        if len(self.base_state.shard_models) != descriptor.shard_count:
            raise ValueError(
                f"D3 state must contain exactly {descriptor.shard_count} shard models"
            )
        if len(self.base_state.shard_versions) != descriptor.shard_count:
            raise ValueError(
                f"D3 state must contain exactly {descriptor.shard_count} shard versions"
            )
        normalized_shard_history(self.base_state)
        if self.config_digest != descriptor.config_digest:
            raise ValueError("D3 config digest differs from the backend descriptor")
        for name, digest in (
            ("dataset_sha256", self.dataset_sha256),
            ("partition_digest", self.partition_digest),
            ("tensor_layout_digest", self.tensor_layout_digest),
        ):
            if len(digest) != 64 or digest.lower() != digest:
                raise ValueError(f"{name} must be canonical lowercase SHA256 hex")
        # Tensor version counters are a useful fast mutation guard for model
        # identity, but they are not a cryptographic proof of partition bytes:
        # some low-level tensor writes can bypass a version bump.  Keep the
        # canonical assignment digest on every state construction so cached
        # identity can never hide partition tampering.
        immutable_payload = _immutable_backend_payload(self.base_state)
        if backend_parent_structure_digest(self.base_state) != self.partition_digest:
            raise ValueError("D3 partition digest does not match immutable parent structure")
        identity_reused = self.base_identity is not None and self.base_identity.binds(
            self.base_state.shard_models,
            self.base_state.shard_assignment,
            immutable_payload,
        )
        if not identity_reused:
            for model in self.base_state.shard_models:
                if tensor_layout_digest(model.state_dict()) != self.tensor_layout_digest:
                    raise ValueError("D3 shard tensor layouts are not identical")
            object.__setattr__(
                self,
                "base_identity",
                D3BaseIdentity.build(
                    self.base_state.shard_models,
                    self.base_state.shard_assignment,
                    self.partition_digest,
                    immutable_payload,
                ),
            )
        assert self.base_identity is not None
        if self.base_identity.partition_digest != self.partition_digest:
            raise ValueError("D3 checkpoint identity partition binding drifted")
        expected_payload_digest = (
            None
            if immutable_payload is None
            else immutable_float32_payload_digest(immutable_payload)
        )
        if self.base_identity.immutable_payload_digest != expected_payload_digest:
            raise ValueError("D3 checkpoint identity immutable payload binding drifted")
        if len(self.base_identity.model_fingerprints) != descriptor.shard_count:
            raise ValueError(
                f"D3 checkpoint identity must bind exactly {descriptor.shard_count} models"
            )
        count = len(self.committed_deletions)
        if self.base_state.step != count or len(self.route_history) != count:
            raise ValueError("D3 state step/order/route counts differ")
        if len(set(self.committed_deletions)) != count:
            raise ValueError("D3 committed deletions must be unique")
        if tuple(sorted(self.committed_deletions)) != self.base_state.deleted_nodes:
            raise ValueError("D3 committed deletions do not match backend deleted_nodes")
        expected_live = count - 4 * self.checkpoint_generation
        if expected_live != len(self.overlays) or not 0 <= expected_live <= 4:
            raise ValueError("D3 overlay count does not match checkpoint cadence")
        if len({entry.request_id for entry in self.overlays}) != len(self.overlays):
            raise ValueError("D3 live overlay request ids must be unique")
        if self.query_cache.state_root is not None:
            cached = self.query_cache.lookup(self.state_root)
            if cached is None or cached.shape[0] != int(self.base_state.data.num_nodes):
                raise ValueError("D3 query cache shape differs from the represented graph")

    def clone(self) -> D3DeltaCacheState:
        # Models/data are isolated for callers that explicitly request a clone;
        # immutable overlay bytes and the read-only derived query cache are safe
        # to share across snapshots with the same canonical state root.
        return D3DeltaCacheState(
            base_state=copy.deepcopy(self.base_state),
            overlays=self.overlays,
            checkpoint_generation=self.checkpoint_generation,
            committed_deletions=self.committed_deletions,
            route_history=self.route_history,
            config_digest=self.config_digest,
            dataset_sha256=self.dataset_sha256,
            partition_digest=self.partition_digest,
            tensor_layout_digest=self.tensor_layout_digest,
            backend_name=self.backend_name,
            backend_version=self.backend_version,
            # The explicit deep-copy creates new model objects, so force one
            # full validation/identity rebuild at this trust boundary.
            base_identity=None,
            query_cache=self.query_cache,
        )

    def materialize_backend_state(self) -> GraphEraserState:
        """Return an isolated exact logical state for an external caller."""

        return self._logical_backend_view(isolate_base_models=True)

    def _logical_backend_view(self, *, isolate_base_models: bool = False) -> GraphEraserState:
        """Construct an exact internal view with copy-on-write overlays."""

        # Base checkpoint models and graph tensors are immutable by D3
        # contract.  Every overlay composition returns a new owner model and
        # every graph deletion returns a new Data object, so cloning all twenty
        # base models here is pure overhead.  Backend mutation paths still take
        # an explicit clone before training.
        materialized = (
            copy.deepcopy(self.base_state) if isolate_base_models else copy.copy(self.base_state)
        )
        models = list(materialized.shard_models)
        for entry in self.overlays:
            models[entry.owner_shard] = compose_parameter_delta(
                models[entry.owner_shard], entry.delta, require_base_fingerprint=True
            )
        materialized.shard_models = tuple(models)
        return materialized

    def represented_state_object(self) -> dict[str, object]:
        histories, sequences = normalized_shard_history(self.base_state)
        overlays_by_shard: dict[int, list[dict[str, object]]] = {
            shard_id: [] for shard_id in range(len(self.base_state.shard_models))
        }
        for entry in self.overlays:
            if entry.owner_shard >= len(self.base_state.shard_models):
                raise ValueError("overlay owner is outside the backend shard range")
            overlays_by_shard[entry.owner_shard].append(
                {
                    "build_step": entry.build_step,
                    "payload_sha256": entry.delta.payload_sha256,
                    "request_id": entry.request_id,
                    "target_node": entry.target_node,
                }
            )
        deleted = (
            getattr(
                self.base_state.data,
                "deleted_mask",
                torch.zeros(int(self.base_state.data.num_nodes), dtype=torch.bool),
            )
            .detach()
            .cpu()
        )
        shards = []
        assert self.base_identity is not None
        for shard_id, _model in enumerate(self.base_state.shard_models):
            shards.append(
                {
                    "base_model_fingerprint": self.base_identity.model_fingerprints[shard_id],
                    "history_digest": histories[shard_id],
                    "history_sequence": sequences[shard_id],
                    "overlays": overlays_by_shard[shard_id],
                    "owner_version": self.base_state.shard_versions[shard_id],
                    "shard_id": shard_id,
                }
            )
        represented = {
            "backend": self.backend_name,
            "backend_version": self.backend_version,
            "checkpoint_generation": self.checkpoint_generation,
            "committed_deletions": len(self.committed_deletions),
            "config_digest": self.config_digest,
            "dataset_sha256": self.dataset_sha256,
            "deleted_train_mask_digest": deleted_train_mask_digest(deleted),
            "deletion_order_digest": deletion_order_digest(self.committed_deletions),
            "partition_digest": self.partition_digest,
            "route_history_digest": route_history_digest(self.route_history),
            "schema": "d3-represented-state-root/v1",
            "shards": shards,
            "tensor_layout_digest": self.tensor_layout_digest,
        }
        return represented

    @cached_property
    def state_root(self) -> str:
        return represented_state_root(self.represented_state_object())

    def export_folded_state(self) -> D3FoldedStateExport:
        if self.overlays:
            raise D3ProtocolError("only a folded state may be exported as a base checkpoint")
        represented = self.represented_state_object()
        payload = encode_base_models(self.base_state.shard_models)
        import hashlib

        return D3FoldedStateExport(
            represented_state=represented,
            state_root=represented_state_root(represented),
            base_models_payload=payload,
            base_models_sha256=hashlib.sha256(payload).hexdigest(),
        )


class GraphAwareDeltaCache:
    """Fail-closed D3 controller; oracle outputs are not accepted as inputs."""

    def __init__(
        self,
        backend: D3GraphBackend,
        *,
        auto_publish_query_cache: bool = True,
    ) -> None:
        self.backend_descriptor = validate_d3_backend(backend)
        self.backend = backend
        self.auto_publish_query_cache = bool(auto_publish_query_cache)

    def initial_state(
        self,
        parent: GraphEraserState,
        *,
        dataset_sha256: str,
    ) -> D3DeltaCacheState:
        parent_copy = self.backend.clone_state(parent)
        if len(parent_copy.shard_models) != self.backend_descriptor.shard_count:
            raise ValueError(
                "D3 initial parent must contain exactly "
                f"{self.backend_descriptor.shard_count} shards"
            )
        histories, sequences = normalized_shard_history(parent_copy)
        parent_copy.shard_history_digests = histories
        parent_copy.shard_local_sequences = sequences
        layout = tensor_layout_digest(parent_copy.shard_models[0].state_dict())
        return D3DeltaCacheState(
            base_state=parent_copy,
            overlays=(),
            checkpoint_generation=0,
            committed_deletions=(),
            route_history=(),
            config_digest=self.backend_descriptor.config_digest,
            dataset_sha256=dataset_sha256,
            partition_digest=backend_parent_structure_digest(parent_copy),
            tensor_layout_digest=layout,
            backend_name=self.backend_descriptor.name,
            backend_version=self.backend_descriptor.version,
        )

    def logical_state_view(self, state: D3DeltaCacheState) -> GraphEraserState:
        """Return a read-only internal view for hashing/metrics code."""

        if isinstance(state, D3DeltaCacheState) and (
            state.backend_name,
            state.backend_version,
        ) != self.backend_descriptor.identity:
            raise D3ProtocolError("D3 state backend identity differs from the controller")
        return state._logical_backend_view()

    def plan_batch(
        self,
        state: D3DeltaCacheState,
        requests: Sequence[DeletionRequest],
    ) -> D3BatchPlan:
        if len(requests) != 4:
            raise D3ProtocolError("D3 current micro-batches must contain exactly four requests")
        owners_seen: set[int] = set()
        plans: list[D3PlannedRequest] = []
        materialized = self.logical_state_view(state)
        targets: set[int] = set()
        for index, request in enumerate(requests):
            if request.step != state.base_state.step + index:
                raise D3ProtocolError("batch request steps are not canonical and consecutive")
            if request.target_node in targets or request.target_node in state.committed_deletions:
                raise D3ProtocolError("D3 deletion targets must be globally unique")
            targets.add(request.target_node)
            if not bool(materialized.data.train_mask[request.target_node]):
                raise D3ProtocolError("D3 requests must target active training nodes")
            owner = self.backend.owner_shard(materialized, request.target_node)
            disposition = (
                BatchDisposition.ELIGIBLE_CANDIDATE
                if owner not in owners_seen
                else BatchDisposition.DIRECT_FRESH
            )
            owners_seen.add(owner)
            plans.append(
                D3PlannedRequest(
                    index=index,
                    request=request,
                    owner_shard=owner,
                    disposition=disposition,
                )
            )
        return D3BatchPlan(batch_start_step=state.base_state.step, requests=tuple(plans))

    def build_candidate(
        self,
        batch_start_state: D3DeltaCacheState,
        request: DeletionRequest,
    ) -> D3ParameterDelta:
        current = self.logical_state_view(batch_start_state)
        return self._build_candidate_from_view(batch_start_state, request, current)

    def _build_candidate_from_view(
        self,
        batch_start_state: D3DeltaCacheState,
        request: DeletionRequest,
        current: GraphEraserState,
    ) -> D3ParameterDelta:
        if request.step < batch_start_state.base_state.step:
            raise D3ProtocolError("candidate request step precedes the batch-start state")
        if not bool(current.data.train_mask[request.target_node]):
            raise D3ProtocolError("candidate target must be an active training node")
        owner = self.backend.owner_shard(current, request.target_node)
        retrained_owner, successor_model, _ = self.backend.retrain_owner(current, request)
        if retrained_owner != owner:
            raise D3ProtocolError("same-backend retraining changed the owner shard")
        header = self._delta_header(batch_start_state, current, request, owner)
        try:
            return parameter_delta_from_models(current.shard_models[owner], successor_model, header)
        except D3CanonicalError as error:
            raise D3ProtocolError("candidate delta serialization failed") from error

    def build_batch_candidates(
        self,
        batch_start_state: D3DeltaCacheState,
        plan: D3BatchPlan,
    ) -> Mapping[int, D3ParameterDelta]:
        if plan.batch_start_step != batch_start_state.base_state.step:
            raise D3ProtocolError("batch plan does not bind the supplied batch-start state")
        result: dict[int, D3ParameterDelta] = {}
        current = self.logical_state_view(batch_start_state)
        for planned in plan.requests:
            if planned.disposition is BatchDisposition.ELIGIBLE_CANDIDATE:
                result[planned.index] = self._build_candidate_from_view(
                    batch_start_state,
                    planned.request,
                    current,
                )
        return result

    def _delta_header(
        self,
        state: D3DeltaCacheState,
        current: GraphEraserState,
        request: DeletionRequest,
        owner: int,
    ) -> D3DeltaHeader:
        histories, _ = normalized_shard_history(current)
        shard_data = exact_shard_data(current.data, current.shard_assignment, owner)
        allowed = (current.shard_assignment == owner) | current.data.test_mask.detach().cpu()
        nodes = canonical_affected_nodes(
            shard_data.edge_index.detach().cpu().to(torch.int64),
            target_node=request.target_node,
            allowed_nodes=allowed,
        )
        return D3DeltaHeader(
            backend=self.backend_descriptor.name,
            backend_version=self.backend_descriptor.version,
            config_digest=state.config_digest,
            partition_digest=state.partition_digest,
            owner_shard=owner,
            owner_version=current.shard_versions[owner],
            owner_history_digest=histories[owner],
            # Unchanged checkpoint owners already have one frozen fingerprint.
            # ``parameter_delta_from_models`` independently rehashes the actual
            # base before accepting the header, so this removes duplicate O(P)
            # header work without weakening the canonical trust boundary.
            base_model_fingerprint=(
                state.base_identity.model_fingerprints[owner]
                if state.base_identity is not None
                and current.shard_models[owner] is state.base_state.shard_models[owner]
                else model_fingerprint(current.shard_models[owner])
            ),
            layout_digest=state.tensor_layout_digest,
            target_node=request.target_node,
            affected_digest=affected_digest(nodes),
            build_step=state.base_state.step,
        )

    def _decode_or_protocol(self, delta: D3ParameterDelta):
        try:
            return decode_parameter_delta(delta)
        except (D3CanonicalError, TypeError) as error:
            raise D3ProtocolError("candidate payload is malformed or unauthenticated") from error

    def _static_candidate_error(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
        *,
        current: GraphEraserState | None = None,
    ) -> tuple[DecodedParameterDelta, GraphEraserState, str | None]:
        decoded = self._decode_or_protocol(delta)
        header = decoded.header
        logical = current if current is not None else self.logical_state_view(state)
        owner = self.backend.owner_shard(logical, request.target_node)
        checks = (
            (header.backend == self.backend_descriptor.name, "backend identity mismatch"),
            (
                header.backend_version == self.backend_descriptor.version,
                "backend version mismatch",
            ),
            (header.config_digest == state.config_digest, "config digest mismatch"),
            (header.partition_digest == state.partition_digest, "partition digest mismatch"),
            (header.layout_digest == state.tensor_layout_digest, "layout digest mismatch"),
            (header.owner_shard == owner, "owner shard mismatch"),
            (header.target_node == request.target_node, "target mismatch"),
            (header.build_step <= state.base_state.step, "candidate was built in the future"),
        )
        for matches, reason in checks:
            if not matches:
                return decoded, logical, reason
        return decoded, logical, None

    def _resolve_candidate_context(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
        *,
        resolver_supported: bool = True,
    ) -> _D3ResolvedCandidate:
        current = self.logical_state_view(state)
        decoded, current, static_error = self._static_candidate_error(
            state, request, delta, current=current
        )
        if static_error is not None:
            return _D3ResolvedCandidate(
                D3DependencyCheck(DependencyVerdict.INVALID, static_error),
                current,
                decoded,
                delta.payload_sha256,
                request.request_id,
                state.state_root,
            )
        if not resolver_supported:
            return _D3ResolvedCandidate(
                D3DependencyCheck(
                    DependencyVerdict.UNKNOWN,
                    "authenticated schema-valid resolver result is unsupported",
                ),
                current,
                decoded,
                delta.payload_sha256,
                request.request_id,
                state.state_root,
            )
        header = decoded.header
        histories, _ = normalized_shard_history(current)
        dynamic_checks = (
            (
                header.owner_version == current.shard_versions[header.owner_shard],
                "owner shard version changed",
            ),
            (
                header.owner_history_digest == histories[header.owner_shard],
                "owner ordered history changed",
            ),
            (
                header.base_model_fingerprint
                == model_fingerprint(current.shard_models[header.owner_shard]),
                "owner logical model fingerprint changed",
            ),
        )
        for matches, reason in dynamic_checks:
            if not matches:
                return _D3ResolvedCandidate(
                    D3DependencyCheck(DependencyVerdict.INVALID, reason),
                    current,
                    decoded,
                    delta.payload_sha256,
                    request.request_id,
                    state.state_root,
                )
        shard_data = exact_shard_data(
            current.data,
            current.shard_assignment,
            header.owner_shard,
        )
        allowed = (
            current.shard_assignment == header.owner_shard
        ) | current.data.test_mask.detach().cpu()
        current_affected = affected_digest(
            canonical_affected_nodes(
                shard_data.edge_index.detach().cpu().to(torch.int64),
                target_node=request.target_node,
                allowed_nodes=allowed,
            )
        )
        if header.affected_digest != current_affected:
            return _D3ResolvedCandidate(
                D3DependencyCheck(
                    DependencyVerdict.INVALID,
                    "two-hop affected-node digest changed",
                ),
                current,
                decoded,
                delta.payload_sha256,
                request.request_id,
                state.state_root,
            )
        return _D3ResolvedCandidate(
            D3DependencyCheck(
                DependencyVerdict.VALID,
                "all owner-shard dependencies match",
            ),
            current,
            decoded,
            delta.payload_sha256,
            request.request_id,
            state.state_root,
        )

    def resolve_candidate(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
        *,
        resolver_supported: bool = True,
    ) -> D3DependencyCheck:
        return self._resolve_candidate_context(
            state,
            request,
            delta,
            resolver_supported=resolver_supported,
        ).check

    def apply_candidate(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
    ) -> D3CacheTransition:
        resolved = self._resolve_candidate_context(state, request, delta)
        if resolved.check.verdict is not DependencyVerdict.VALID:
            raise D3CandidateRejected(resolved.check)
        return self._commit_candidate(state, request, delta, resolved)

    def route_candidate(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
        *,
        resolver_supported: bool = True,
    ) -> tuple[D3DependencyCheck, D3CacheTransition]:
        """Resolve exactly once and execute the registered fail-closed route."""

        resolved = self._resolve_candidate_context(
            state, request, delta, resolver_supported=resolver_supported
        )
        check = resolved.check
        if check.verdict is DependencyVerdict.VALID:
            return check, self._commit_candidate(state, request, delta, resolved)
        if check.verdict is DependencyVerdict.INVALID:
            return check, self.apply_fresh(state, request, route=CommitRoute.FRESH_INVALID)
        if check.verdict is DependencyVerdict.UNKNOWN:
            return check, self.apply_fresh(state, request, route=CommitRoute.FRESH_UNKNOWN)
        raise D3ProtocolError("resolver returned an unregistered verdict")

    def _commit_candidate(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
        resolved: _D3ResolvedCandidate,
    ) -> D3CacheTransition:
        if len(state.overlays) >= 4:
            raise D3ProtocolError("four live overlays must be folded before another commit")
        if resolved.check.verdict is not DependencyVerdict.VALID:
            raise D3ProtocolError("candidate commit lacks one valid resolved context")
        if (
            resolved.state_root != state.state_root
            or resolved.request_id != request.request_id
            or resolved.delta_sha256 != delta.payload_sha256
        ):
            raise D3ProtocolError("candidate commit context binding drifted")
        decoded = resolved.decoded
        current = resolved.current
        try:
            successor_model = compose_parameter_delta(
                current.shard_models[decoded.header.owner_shard],
                delta,
                # The exact same model object was fingerprint-verified in the
                # private synchronous resolution context above.  Rehashing it
                # here was duplicate O(P) work, not an additional trust gate.
                require_base_fingerprint=False,
            )
        except D3CanonicalError as error:
            raise D3ProtocolError("candidate composition failed") from error
        successor = self._logical_successor(
            current, request, decoded.header.owner_shard, successor_model
        )
        output = self.backend.ensemble_output(successor)
        next_state = self._record_successor(state, successor, request, delta, CommitRoute.CANDIDATE)
        if self.auto_publish_query_cache:
            next_state.query_cache.store(next_state.state_root, output.probabilities)
        return D3CacheTransition(
            output=output,
            next_state=next_state,
            route=CommitRoute.CANDIDATE,
            dependency_verdict=DependencyVerdict.VALID,
            admitted=True,
            transition_delta=delta,
        )

    def forced_candidate_output(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
    ) -> PredictionOutput:
        """Offline gold-only stale composition; it never mutates/admit the service state."""

        current = self.logical_state_view(state)
        decoded, current, static_error = self._static_candidate_error(
            state, request, delta, current=current
        )
        if static_error is not None and static_error not in {
            "candidate was built in the future",
        }:
            # Dynamic dependency mismatches are deliberately ignored, but a
            # different backend/target/layout is not a meaningful gold shadow.
            raise D3ProtocolError(f"forced candidate has invalid static metadata: {static_error}")
        try:
            successor_model = compose_parameter_delta(
                current.shard_models[decoded.header.owner_shard],
                delta,
                require_base_fingerprint=False,
            )
        except D3NonFiniteCompositionError as error:
            raise D3ForcedCandidateUnsafe(
                "forced stale candidate produced non-finite parameter bits"
            ) from error
        except D3CanonicalError as error:
            raise D3ProtocolError("forced candidate composition failed") from error
        successor = self._logical_successor(
            current, request, decoded.header.owner_shard, successor_model
        )
        return self.backend.ensemble_output(successor)

    def apply_fresh(
        self,
        state: D3DeltaCacheState,
        request: DeletionRequest,
        *,
        route: CommitRoute,
    ) -> D3CacheTransition:
        if route not in {
            CommitRoute.FRESH_DIRECT,
            CommitRoute.FRESH_INVALID,
            CommitRoute.FRESH_UNKNOWN,
            CommitRoute.FRESH_ORACLE,
        }:
            raise D3ProtocolError("Fresh fallback route is not registered")
        if len(state.overlays) >= 4:
            raise D3ProtocolError("four live overlays must be folded before another commit")
        current = self.logical_state_view(state)
        owner = self.backend.owner_shard(current, request.target_node)
        fresh = self.backend.fresh_unlearn(current, request)
        header = self._delta_header(state, current, request, owner)
        try:
            delta = parameter_delta_from_models(
                current.shard_models[owner], fresh.next_state.shard_models[owner], header
            )
        except D3CanonicalError as error:
            raise D3ProtocolError("Fresh successor delta serialization failed") from error
        next_state = self._record_successor(state, fresh.next_state, request, delta, route)
        if self.auto_publish_query_cache:
            next_state.query_cache.store(next_state.state_root, fresh.output.probabilities)
        verdict = {
            CommitRoute.FRESH_INVALID: DependencyVerdict.INVALID,
            CommitRoute.FRESH_UNKNOWN: DependencyVerdict.UNKNOWN,
        }.get(route)
        return D3CacheTransition(
            output=fresh.output,
            next_state=next_state,
            route=route,
            dependency_verdict=verdict,
            admitted=False,
            transition_delta=delta,
            fresh_reference_output=fresh.output,
        )

    def _logical_successor(
        self,
        current: GraphEraserState,
        request: DeletionRequest,
        owner: int,
        successor_model: torch.nn.Module,
    ) -> GraphEraserState:
        if request.step != current.step:
            raise D3ProtocolError("request step does not match the current logical state")
        if request.target_node in current.deleted_nodes:
            raise D3ProtocolError("duplicate deletion target")
        data = delete_node(current.data, request.target_node).cpu()
        models = list(current.shard_models)
        models[owner] = successor_model.cpu()
        versions = list(current.shard_versions)
        versions[owner] += 1
        histories, sequences = advance_shard_history(current, owner, request.target_node)
        successor = copy.copy(current)
        successor.data = data
        successor.shard_models = tuple(models)
        successor.shard_assignment = current.shard_assignment
        successor.shard_versions = tuple(versions)
        successor.step = current.step + 1
        successor.graph_version = current.graph_version + 1
        successor.model_version = current.model_version + 1
        successor.deleted_nodes = tuple(
            sorted((*current.deleted_nodes, request.target_node))
        )
        successor.seed = current.seed
        successor.shard_history_digests = histories
        successor.shard_local_sequences = sequences
        return successor

    def _record_successor(
        self,
        prior: D3DeltaCacheState,
        logical_successor: GraphEraserState,
        request: DeletionRequest,
        delta: D3ParameterDelta,
        route: CommitRoute,
    ) -> D3DeltaCacheState:
        decoded = self._decode_or_protocol(delta)
        # Keep the checkpoint models immutable and append only the authenticated
        # owner delta.  Copying every base model on every deletion was O(20P)
        # memory traffic unrelated to the actual owner update.
        persistent_base = copy.copy(logical_successor)
        persistent_base.shard_models = prior.base_state.shard_models
        persistent_base.shard_assignment = prior.base_state.shard_assignment
        entry = D3OverlayEntry(
            request_id=request.request_id,
            target_node=request.target_node,
            build_step=decoded.header.build_step,
            owner_shard=decoded.header.owner_shard,
            delta=delta,
        )
        return D3DeltaCacheState(
            base_state=persistent_base,
            overlays=(*prior.overlays, entry),
            checkpoint_generation=prior.checkpoint_generation,
            committed_deletions=(*prior.committed_deletions, request.target_node),
            route_history=(*prior.route_history, route.value),
            config_digest=prior.config_digest,
            dataset_sha256=prior.dataset_sha256,
            partition_digest=prior.partition_digest,
            tensor_layout_digest=prior.tensor_layout_digest,
            backend_name=prior.backend_name,
            backend_version=prior.backend_version,
            base_identity=prior.base_identity,
        )

    def _query_many(
        self,
        state: D3DeltaCacheState,
        node_groups: Sequence[np.ndarray | torch.Tensor],
        *,
        consume: bool,
    ) -> tuple[D3QueryResult, ...]:
        groups = tuple(node_groups)
        if not groups:
            raise D3ProtocolError("D3 query_many requires at least one node group")
        data = state.base_state.data
        node_count = int(data.num_nodes)
        test_mask = data.test_mask.detach().cpu().numpy()
        validated_groups: list[np.ndarray] = []
        for node_ids in groups:
            if isinstance(node_ids, torch.Tensor):
                if node_ids.device.type != "cpu" or node_ids.dtype is not torch.int64:
                    raise D3ProtocolError("query node ids must be CPU int64")
                nodes = node_ids.detach().contiguous().numpy().copy()
            else:
                nodes = np.asarray(node_ids)
                if nodes.dtype != np.dtype(np.int64):
                    raise D3ProtocolError("query node ids must already be NumPy int64")
                nodes = np.ascontiguousarray(nodes).copy()
            if nodes.shape != (32,) or len(set(int(node) for node in nodes)) != 32:
                raise D3ProtocolError("D3 query requires 32 distinct nodes")
            if np.any(nodes < 0) or np.any(nodes >= node_count):
                raise D3ProtocolError("query node id is outside the graph")
            if not np.all(test_mask[nodes]):
                raise D3ProtocolError("query nodes must all be retained test nodes")
            validated_groups.append(nodes)

        state_root = state.state_root
        if consume:
            full_probabilities = state.query_cache.consume(
                state_root,
                expected_rows=node_count,
            )
        else:
            full_probabilities = state.query_cache.lookup(state_root)
        if full_probabilities is None:
            current = self.logical_state_view(state)
            full = self.backend.ensemble_output(current)
            if consume:
                # There is no future cache consumer on this branch.  Keep one
                # isolated transient owner instead of store -> rehash -> evict.
                full_probabilities = state.query_cache.materialize_transient(
                    full.probabilities,
                    expected_rows=node_count,
                )
            else:
                full_probabilities = state.query_cache.store(
                    state_root,
                    full.probabilities,
                )
        if full_probabilities.shape[0] != node_count:
            raise D3ProtocolError("query cache row count differs from the represented graph")

        results: list[D3QueryResult] = []
        for nodes in validated_groups:
            probabilities = np.ascontiguousarray(full_probabilities[nodes])
            if probabilities.dtype != np.dtype(np.float32):
                raise D3ProtocolError("query probabilities lost the frozen float32 dtype")
            results.append(
                D3QueryResult(
                    node_ids=nodes,
                    probabilities=probabilities,
                    selected_node_sha256=selected_node_sha256(nodes),
                    output_sha256=probability_output_sha256(probabilities, expected_rows=32),
                )
            )
        return tuple(results)

    def query_many(
        self,
        state: D3DeltaCacheState,
        node_groups: Sequence[np.ndarray | torch.Tensor],
    ) -> tuple[D3QueryResult, ...]:
        """Serve several exact query groups from one persistent materialization.

        One service call binds the represented state once, verifies or fills the
        full-probability cache once, and then derives each frozen 32-node query.
        Per-group validation and output hashes are unchanged from ``query``.
        """

        return self._query_many(state, node_groups, consume=False)

    def query_many_consume(
        self,
        state: D3DeltaCacheState,
        node_groups: Sequence[np.ndarray | torch.Tensor],
    ) -> tuple[D3QueryResult, ...]:
        """Serve all query groups and release the authenticated full cache.

        Query groups are validated before cache consumption.  The exact full
        materialization is state-root/digest authenticated before release, and
        each returned slice owns independent contiguous bytes.  Consequently a
        successful call returns with zero query-cache resident bytes, whereas
        authentication failure leaves the suspect cache intact and fails closed.
        """

        return self._query_many(state, node_groups, consume=True)

    def query(
        self,
        state: D3DeltaCacheState,
        node_ids: np.ndarray | torch.Tensor,
    ) -> D3QueryResult:
        return self.query_many(state, (node_ids,))[0]

    def fold(self, state: D3DeltaCacheState) -> D3DeltaCacheState:
        if len(state.overlays) != 4 or state.base_state.step % 4 != 0:
            raise D3ProtocolError("D3 fold requires exactly four committed live overlays")
        materialized = self.logical_state_view(state)
        folded = D3DeltaCacheState(
            base_state=materialized,
            overlays=(),
            checkpoint_generation=state.checkpoint_generation + 1,
            committed_deletions=state.committed_deletions,
            route_history=state.route_history,
            config_digest=state.config_digest,
            dataset_sha256=state.dataset_sha256,
            partition_digest=state.partition_digest,
            tensor_layout_digest=state.tensor_layout_digest,
            backend_name=state.backend_name,
            backend_version=state.backend_version,
            # Folding replaces the checkpoint models; compute and validate one
            # new identity here, then reuse it for the next four transitions.
            base_identity=None,
        )
        cached = state.query_cache.lookup(state.state_root)
        if cached is not None:
            folded.query_cache.store(folded.state_root, cached)
        # Force deterministic checkpoint bytes during the scientific fold path.
        folded.export_folded_state()
        return folded

    def restart_from_folded_state(
        self,
        state: D3DeltaCacheState,
    ) -> D3DeltaCacheState:
        if state.overlays:
            raise D3ProtocolError("restart requires a folded checkpoint state")
        before = state.export_folded_state()
        restarted = state.clone()
        after = restarted.export_folded_state()
        if (
            before.state_root != after.state_root
            or before.base_models_payload != after.base_models_payload
        ):
            raise D3ProtocolError("folded-state restart changed canonical bytes")
        return restarted


def create_graph_aware_deltacache(
    backend: D3GraphBackend,
) -> GraphAwareDeltaCache:
    return GraphAwareDeltaCache(backend)


__all__ = [
    "BatchDisposition",
    "CommitRoute",
    "D3BatchPlan",
    "D3BaseIdentity",
    "D3CacheTransition",
    "D3CandidateRejected",
    "D3_CONFIG_DIGEST",
    "D3DeltaCacheState",
    "D3DependencyCheck",
    "D3FoldedStateExport",
    "D3ForcedCandidateUnsafe",
    "D3OverlayEntry",
    "D3PlannedRequest",
    "D3ProtocolError",
    "D3QueryResult",
    "D3QueryCache",
    "DependencyVerdict",
    "GraphAwareDeltaCache",
    "create_graph_aware_deltacache",
]
