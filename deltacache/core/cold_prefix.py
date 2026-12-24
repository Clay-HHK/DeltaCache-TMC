"""Opt-in cold-prefix candidates, with deferred binding to D3 XOR storage.

Only the existing fixed-seed plain retraining implementation is admitted.
Projected views are training inputs, never committed model states. Successor
weights are authenticated, dependency-checked, then encoded against the real
commit-time base before entering the ordinary D3 commit/fold/restart path.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from collections.abc import Sequence

import torch

from deltacache.state.backends.grapheraser import GraphEraserAdapter, normalized_shard_history
from deltacache.state.contracts import DeletionRequest
from .adapter import (GraphAwareDeltaCache, D3ProtocolError, D3CandidateRejected,
                      D3DependencyCheck, DependencyVerdict, CommitRoute)
from .backend import D3GraphEraserExecutionMixin
from .capabilities import (D3_GRAPHREVOKER_BACKEND, D3_PLAIN_BACKEND, D3_PLAIN_SAGE_BACKEND,
                           D3_PLAIN_SENSITIVITY_BACKENDS, validate_d3_backend)
from .canonical import (canonical_json_bytes, encode_base_models, decode_base_models,
                        parameter_delta_from_models, D3CanonicalError)
from .content_cache import backend_digests

COLD_PREFIX_SCHEMA = "deltacache-cold-prefix-successor/v1"
COLD_PREFIX_ALGORITHM = "deltacache-cold-prefix-exact-content-resident/v2"


def require_cold_plain(backend: object) -> None:
    # Compare code objects so that a backend with modified retraining code is rejected.
    descriptor = validate_d3_backend(backend)
    # GraphRevoker: the same cold retraining rule with parent-frozen aggregation weights.
    if (descriptor not in (D3_PLAIN_BACKEND, *D3_PLAIN_SENSITIVITY_BACKENDS, D3_PLAIN_SAGE_BACKEND, D3_GRAPHREVOKER_BACKEND)
            or (descriptor != D3_PLAIN_BACKEND and backend.config.num_shards != descriptor.shard_count)
            or getattr(getattr(backend._retrain_target,"__func__",None),"__code__",None) != GraphEraserAdapter._retrain_target.__code__
            or getattr(getattr(backend.retrain_owner,"__func__",None),"__code__",None) != D3GraphEraserExecutionMixin.retrain_owner.__code__):
        raise TypeError("Cold prefix requires the registered fixed-seed plain retraining rule")


def tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(canonical_json_bytes([str(value.dtype), list(value.shape)]))
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def training_config_digest(backend: object) -> str:
    settings = asdict(backend.config)
    # These affect execution/representation, not the cold training function.
    for key in ("data_root", "device", "stream_id", "reuse_owner_predictions"):
        settings.pop(key, None)
    return hashlib.sha256(canonical_json_bytes(settings)).hexdigest()


def prepare_cold_prefix_views(backend: object, view: object, requests: Sequence[DeletionRequest]) -> tuple:
    require_cold_plain(backend)
    if not 1 <= len(requests) <= 4 or len({r.target_node for r in requests}) != len(requests):
        raise D3ProtocolError("Cold prefix requires 1..4 unique visible requests")
    service = GraphAwareDeltaCache(backend, auto_publish_query_cache=False)
    views = []
    for request in requests:
        if (request.step != view.step or not 0 <= request.target_node < int(view.data.num_nodes)
                or not bool(view.data.train_mask[request.target_node])
                or request.target_node in view.deleted_nodes):
            raise D3ProtocolError("Cold prefix requires consecutive active train-node deletions")
        views.append(view)
        owner = backend.owner_shard(view, request.target_node)
        # Old model is an explicit placeholder: cold training never reads it.
        view = service._logical_successor(view, request, owner, view.shard_models[owner])
    return tuple(views)


@dataclass(frozen=True)
class ColdPrefixContext:
    dataset_sha256: str
    partition_digest: str
    layout_digest: str

    @classmethod
    def from_state(cls, state: object) -> "ColdPrefixContext":
        return cls(state.dataset_sha256, state.partition_digest, state.tensor_layout_digest)


def _header(backend: object, context: ColdPrefixContext, view: object, request: DeletionRequest) -> bytes:
    if (request.step != view.step or not 0 <= request.target_node < int(view.data.num_nodes)
            or not bool(view.data.train_mask[request.target_node]) or request.target_node in view.deleted_nodes):
        raise D3ProtocolError("Candidate request does not bind the current active prefix")
    owner = backend.owner_shard(view, request.target_node)
    assignment = view.shard_assignment.detach().cpu()
    edges = view.data.edge_index.detach().cpu()
    allowed = (assignment == owner) | view.data.test_mask.detach().cpu()
    keep = allowed[edges[0]] & allowed[edges[1]] & (edges[0] != request.target_node) & (edges[1] != request.target_node)
    mask = view.data.train_mask.detach().cpu() & (assignment == owner)
    mask[request.target_node] = False
    histories, _ = normalized_shard_history(view)
    digests = backend_digests(backend)
    return canonical_json_bytes({
        "schema":COLD_PREFIX_SCHEMA, "backend":backend.d3_backend_name, "version":backend.d3_backend_version,
        "config":training_config_digest(backend), "context":asdict(context),
        "request_id":request.request_id, "step":request.step, "target":request.target_node,
        "owner":owner, "owner_version":view.shard_versions[owner], "owner_history":histories[owner],
        "seed":view.seed, "seed_namespace":backend.initial_seed_namespace,
        "deleted_prefix":list(view.deleted_nodes), "assignment":digests.digest('assignment',assignment),
        "training_input":{name:digests.digest(name,tensor) for name,tensor in (
            ("x",view.data.x),("y",view.data.y),("edge_index",edges[:,keep]),("train_mask",mask))},
    })


@dataclass(frozen=True)
class ColdPrefixCandidate:
    header: bytes
    model_payload: bytes
    sha256: str


def build_cold_prefix_candidate(backend: object, context: ColdPrefixContext, view: object,
                                request: DeletionRequest) -> ColdPrefixCandidate:
    require_cold_plain(backend)
    header = _header(backend, context, view, request)
    owner, model, _ = backend.retrain_owner(view, request)
    if owner != backend.owner_shard(view,request.target_node):
        raise D3ProtocolError("Cold training changed the target owner")
    payload = encode_base_models((model.cpu(),))
    return ColdPrefixCandidate(header,payload,hashlib.sha256(header+payload).hexdigest())


def resolve_cold_prefix_candidate(backend: object, context: ColdPrefixContext, current: object,
                                  request: DeletionRequest, candidate: ColdPrefixCandidate) -> tuple:
    require_cold_plain(backend)
    if (not isinstance(candidate,ColdPrefixCandidate) or not isinstance(candidate.header,bytes)
            or not isinstance(candidate.model_payload,bytes)
            or hashlib.sha256(candidate.header+candidate.model_payload).hexdigest()!=candidate.sha256):
        raise D3ProtocolError("Cold candidate payload integrity failure")
    expected = _header(backend,context,current,request)
    if candidate.header != expected:
        return D3DependencyCheck(DependencyVerdict.INVALID,"cold read set or request binding changed"),None
    owner = backend.owner_shard(current,request.target_node)
    try:
        model, = decode_base_models(candidate.model_payload,(current.shard_models[owner],))
    except (D3CanonicalError,TypeError,ValueError) as error:
        raise D3ProtocolError("Cold candidate model payload is malformed") from error
    return D3DependencyCheck(DependencyVerdict.VALID,"cold training inputs and ordered prefix match"),model


class ColdPrefixDeltaCache(GraphAwareDeltaCache):
    """Native D3 opt-in extension; legacy first-owner/XOR APIs stay unchanged."""
    algorithm_version = COLD_PREFIX_ALGORITHM

    def __init__(self, backend: object, *, auto_publish_query_cache: bool = True) -> None:
        require_cold_plain(backend)
        super().__init__(backend,auto_publish_query_cache=auto_publish_query_cache)

    def prepare_prefix_batch(self, state: object, requests: Sequence[DeletionRequest]) -> tuple:
        if len(requests)!=4 or state.overlays:
            raise D3ProtocolError("Cold prefix batch requires four requests at a folded boundary")
        return prepare_cold_prefix_views(self.backend,self.logical_state_view(state),requests)

    def build_prefix_candidate(self, state: object, view: object, request: DeletionRequest) -> ColdPrefixCandidate:
        return build_cold_prefix_candidate(self.backend,ColdPrefixContext.from_state(state),view,request)

    def route_prefix_candidate(self, state: object, request: DeletionRequest,
                               candidate: ColdPrefixCandidate) -> tuple:
        current = self.logical_state_view(state)
        check, model = resolve_cold_prefix_candidate(self.backend,ColdPrefixContext.from_state(state),current,request,candidate)
        if check.verdict is not DependencyVerdict.VALID:
            return check,self.apply_fresh(state,request,route=CommitRoute.FRESH_INVALID)
        owner = self.backend.owner_shard(current,request.target_node)
        # Bind storage to the real current model, not to a projected placeholder.
        delta = parameter_delta_from_models(current.shard_models[owner],model,
                                             self._delta_header(state,current,request,owner))
        return check,self.apply_candidate(state,request,delta)

    def apply_prefix_candidate(self, state: object, request: DeletionRequest,
                               candidate: ColdPrefixCandidate) -> object:
        current = self.logical_state_view(state)
        check,model = resolve_cold_prefix_candidate(self.backend,ColdPrefixContext.from_state(state),current,request,candidate)
        if check.verdict is not DependencyVerdict.VALID:
            raise D3CandidateRejected(check)
        owner = self.backend.owner_shard(current,request.target_node)
        delta = parameter_delta_from_models(current.shard_models[owner],model,
                                             self._delta_header(state,current,request,owner))
        return self.apply_candidate(state,request,delta)
