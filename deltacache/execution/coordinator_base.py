"""Coordinator fast paths for the sliding-window DeltaCache driver.

Every function returns bitwise-identical values to the code it replaces, and
no content check is skipped on the basis of object identity or version
counters. Only DeltaCache uses these paths; the baselines are unchanged.
  a. FastExactTensorDigests: byte comparison on 8-byte words.
  b. fast_pack_cold_view: pack_cold_view with the same comparison.
  c. FastOwnerPredictionCache: identical prediction keys; an owner model
     fingerprint is reused only after all of its state_dict bytes match.
  d. delete_node_shared_static: graph_ops.delete_node without copying features
     and labels, which a deletion never modifies.
  e. BaseCoordinatorMixin: filters the owner's edges directly instead of cloning
     the graph, and uses a vectorized distance-2 closure.
"""
from __future__ import annotations

import copy
from dataclasses import fields
import hashlib

import numpy as np
import torch

from deltacache.core import cold_prefix as cp
from deltacache.core.adapter import (_D3ResolvedCandidate, D3DependencyCheck, D3ProtocolError,
                                                DependencyVerdict)
from deltacache.core.canonical import (D3CanonicalError, D3DeltaHeader, affected_digest,
                                                  canonical_json_bytes, model_fingerprint)
from deltacache.core.compact_prefix import CompactColdView
from deltacache.core.content_cache import ExactTensorDigests, backend_digests
from deltacache.core.prediction_reuse import ExactOwnerPredictionCache
from deltacache.state.backends.grapheraser import (GraphEraserState, advance_shard_history,
                                                         normalized_shard_history)
from deltacache.state.graph_ops import flatten_parameters
from deltacache.state.outputs import PredictionOutput


def equal_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact equality of two uint8 buffers, compared as 8-byte words."""
    if a.nbytes != b.nbytes:
        return False
    words = a.nbytes // 8 * 8
    if words and not np.array_equal(a[:words].view(np.uint64), b[:words].view(np.uint64)):
        return False
    return bool(np.array_equal(a[words:], b[words:]))


def _bytes(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().contiguous().numpy().reshape(-1).view(np.uint8)


class FastExactTensorDigests(ExactTensorDigests):
    def digest(self, role, tensor: torch.Tensor) -> str:
        value = tensor.detach().cpu().contiguous()
        layout = (str(value.dtype), tuple(value.shape))
        array = value.numpy().reshape(-1).view(np.uint8)
        old = self.entries.get(role)
        if old is not None and old[0] == layout and equal_bytes(array, old[1]):
            self.entries.move_to_end(role)
            self.hits += 1
            return old[2]
        payload = array.tobytes()
        digest = hashlib.sha256(canonical_json_bytes([layout[0], list(layout[1])]))
        digest.update(payload)
        result = digest.hexdigest()
        self.entries[role] = (layout, np.frombuffer(payload, dtype=np.uint8), result)
        self.entries.move_to_end(role)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
        self.misses += 1
        return result


class ExactModelDigests:
    """model_fingerprint reuse only when names, dtypes, shapes and all bytes match."""

    def __init__(self) -> None:
        self.entries: dict = {}
        self.hits = self.misses = 0

    def digest(self, role, model: torch.nn.Module) -> str:
        items = [(name, tensor.detach().cpu().contiguous()) for name, tensor in model.state_dict().items()]
        layout = tuple((name, str(t.dtype), tuple(t.shape)) for name, t in items)
        old = self.entries.get(role)
        if old is not None and old[0] == layout and all(
                equal_bytes(_bytes(t), snapshot) for (_, t), snapshot in zip(items, old[1])):
            self.hits += 1
            return old[2]
        result = model_fingerprint(model)
        self.entries[role] = (layout, [_bytes(t).copy() for _, t in items], result)
        self.misses += 1
        return result

    @property
    def snapshot_bytes(self) -> int:
        return sum(s.nbytes for entry in self.entries.values() for s in entry[1])


def same_tensor_bytes(left: torch.Tensor, right: torch.Tensor) -> bool:
    return left.dtype == right.dtype and left.shape == right.shape and equal_bytes(_bytes(left), _bytes(right))


def fast_pack_cold_view(backend: object, view: GraphEraserState) -> CompactColdView:
    cp.require_cold_plain(backend)
    cache = backend_digests(backend)
    static, overrides = {}, {}
    for name in ('x', 'y'):
        value = getattr(view.data, name)
        static[name] = cache.digest(name, value)
        if not same_tensor_bytes(value, getattr(backend._data, name)):
            overrides[name] = value.detach().cpu()
    return CompactColdView(
        state_fields={f.name: getattr(view, f.name) for f in fields(GraphEraserState)
                      if f.name not in ('data', 'shard_models')},
        data_fields={name: value for name, value in view.data.to_dict().items() if name not in ('x', 'y')},
        static_digests=static, static_overrides=overrides, model_count=len(view.shard_models))


class FastOwnerPredictionCache(ExactOwnerPredictionCache):
    def __init__(self, backend: object) -> None:
        super().__init__(backend)
        self.model_digests = ExactModelDigests()

    def output(self, state: object) -> PredictionOutput:
        backend = self.backend
        assignment = state.shard_assignment.detach().cpu()
        test_mask = state.data.test_mask.detach().cpu()
        edges = state.data.edge_index.detach().cpu()
        digests = backend_digests(backend)
        feature_key = digests.digest('x', state.data.x)
        device_key = (feature_key, str(backend.device))
        if self.feature_entry is None or self.feature_entry[0] != device_key:
            self.feature_entry = (device_key, state.data.x.detach().to(backend.device, copy=True))
        features = self.feature_entry[1]
        models = state.shard_models[:backend.active_shard_count]
        probabilities = torch.zeros((int(state.data.num_nodes), int(state.data.y.max().item())+1), device=backend.device)
        for owner, model in enumerate(models):
            allowed = (assignment == owner) | test_mask
            shard_edges = edges[:, allowed[edges[0]] & allowed[edges[1]]]
            key = (feature_key, digests.digest(('prediction_edges', owner), shard_edges),
                   self.model_digests.digest(owner, model), str(backend.device))
            entry = self.entries.get(owner)
            if entry is None or entry[0] != key:
                with torch.no_grad():
                    value = torch.nn.functional.softmax(backend._functional_model_output(
                        model, features, shard_edges.to(backend.device)), dim=1)
                self._store(owner, key, value)
                self.model_evaluations += 1
            probabilities += self._load(owner)
        probabilities /= len(models)
        deleted = getattr(state.data, 'deleted_mask', torch.zeros(int(state.data.num_nodes), dtype=torch.bool))
        eval_mask = test_mask & ~deleted.detach().cpu()
        probabilities = probabilities.cpu()
        accuracy = float((probabilities.argmax(dim=1)[eval_mask] == state.data.y.detach().cpu()[eval_mask]).float().mean())
        parameters = torch.cat([flatten_parameters(model) for model in models]).numpy()
        return PredictionOutput(probabilities=probabilities.numpy(), parameters=parameters,
                                eval_mask=eval_mask.numpy(), accuracy=accuracy)


def install(backend: object, transport_backend: object) -> None:
    """Replace the per-run caches after reset_prediction_cache; values are unchanged."""
    backend._cold_tensor_digests = FastExactTensorDigests()
    transport_backend._cold_tensor_digests = FastExactTensorDigests()
    if backend.config.reuse_owner_predictions:
        backend._owner_prediction_cache = FastOwnerPredictionCache(backend)


def delete_node_shared_static(data, target_node: int):
    """graph_ops.delete_node values; x and y are shared instead of copied."""
    if target_node < 0 or target_node >= int(data.num_nodes):
        raise ValueError('target node is outside the graph')
    keys = data.keys() if callable(data.keys) else data.keys
    updated = data.clone(*[key for key in keys if key not in ('x', 'y')])
    updated.x, updated.y = data.x, data.y
    edge_keep = (updated.edge_index[0] != target_node) & (updated.edge_index[1] != target_node)
    original_edges = int(updated.edge_index.shape[1])
    updated.edge_index = updated.edge_index[:, edge_keep]
    for attribute in ('edge_attr', 'edge_weight'):
        value = getattr(updated, attribute, None)
        if value is not None and len(value) == original_edges:
            setattr(updated, attribute, value[edge_keep])
    for mask_name in ('train_mask', 'val_mask', 'test_mask'):
        mask = getattr(updated, mask_name, None)
        if mask is not None:
            mask = mask.clone()
            mask[target_node] = False
            setattr(updated, mask_name, mask)
    deleted_mask = getattr(updated, 'deleted_mask', None)
    if deleted_mask is None:
        deleted_mask = torch.zeros(int(updated.num_nodes), dtype=torch.bool)
    else:
        deleted_mask = deleted_mask.clone().cpu()
    deleted_mask[target_node] = True
    updated.deleted_mask = deleted_mask
    if ((updated.edge_index[0] == target_node) | (updated.edge_index[1] == target_node)).any():
        raise RuntimeError('node deletion left an incident edge')
    return updated


def fast_affected_nodes(edge_index: torch.Tensor, *, target_node: int,
                        allowed_nodes: torch.Tensor | None = None) -> tuple[int, ...]:
    """canonical_affected_nodes semantics: sorted undirected distance<=2 closure."""
    if not isinstance(edge_index, torch.Tensor) or edge_index.shape[0] != 2:
        raise D3CanonicalError('edge_index must have shape (2,E)')
    if edge_index.dtype is not torch.int64:
        raise D3CanonicalError('edge_index must be int64')
    if target_node < 0:
        raise D3CanonicalError('target_node must be non-negative')
    source, target = edge_index.detach().cpu().contiguous().numpy()
    keep = source != target
    if allowed_nodes is not None:
        if allowed_nodes.dtype is torch.bool:
            members = allowed_nodes.detach().cpu().nonzero(as_tuple=True)[0].numpy()
        elif allowed_nodes.dtype is torch.int64:
            members = allowed_nodes.detach().cpu().numpy()
        else:
            raise D3CanonicalError('allowed_nodes must be bool mask or int64 vector')
        if not np.isin(target_node, members):
            raise D3CanonicalError('target_node is outside the allowed owner graph')
        keep &= np.isin(source, members) & np.isin(target, members)
    source, target = source[keep], target[keep]
    size = int(max(source.max(initial=-1), target.max(initial=-1), target_node)) + 1
    visited = np.zeros(size, dtype=bool)
    frontier = np.zeros(size, dtype=bool)
    visited[target_node] = frontier[target_node] = True
    for _ in range(2):
        following = np.zeros(size, dtype=bool)
        following[target[frontier[source]]] = True
        following[source[frontier[target]]] = True
        following &= ~visited
        visited |= following
        frontier = following
    return tuple(int(node) for node in np.flatnonzero(visited))


def owner_affected_digest(current: GraphEraserState, owner: int, target_node: int) -> str:
    """exact_shard_data(...).edge_index and the adapter's allowed mask, without a graph clone."""
    assignment = current.shard_assignment.detach().cpu()
    test_mask = current.data.test_mask.detach().cpu()
    if len(assignment) != int(current.data.num_nodes) or len(test_mask) != int(current.data.num_nodes):
        raise ValueError('shard assignment and test mask must contain one entry per graph node')
    allowed = (assignment == owner) | test_mask
    edges = current.data.edge_index.detach().cpu()
    shard_edges = edges[:, allowed[edges[0]] & allowed[edges[1]]].to(torch.int64)
    allowed_nodes = (current.shard_assignment == owner) | current.data.test_mask.detach().cpu()
    return affected_digest(fast_affected_nodes(shard_edges, target_node=target_node, allowed_nodes=allowed_nodes))


class BaseCoordinatorMixin:
    """Mix in before a TransactionalColdPrefixDeltaCache subclass (method arm only)."""
    coordinator = 'pipeline'

    def _logical_successor(self, current, request, owner, successor_model):
        if request.step != current.step:
            raise D3ProtocolError('request step does not match the current logical state')
        if request.target_node in current.deleted_nodes:
            raise D3ProtocolError('duplicate deletion target')
        data = delete_node_shared_static(current.data, request.target_node).cpu()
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
        successor.deleted_nodes = tuple(sorted((*current.deleted_nodes, request.target_node)))
        successor.seed = current.seed
        successor.shard_history_digests = histories
        successor.shard_local_sequences = sequences
        return successor

    def _delta_header(self, state, current, request, owner) -> D3DeltaHeader:
        histories, _ = normalized_shard_history(current)
        return D3DeltaHeader(
            backend=self.backend_descriptor.name, backend_version=self.backend_descriptor.version,
            config_digest=state.config_digest, partition_digest=state.partition_digest,
            owner_shard=owner, owner_version=current.shard_versions[owner],
            owner_history_digest=histories[owner],
            base_model_fingerprint=(
                state.base_identity.model_fingerprints[owner]
                if state.base_identity is not None
                and current.shard_models[owner] is state.base_state.shard_models[owner]
                else model_fingerprint(current.shard_models[owner])),
            layout_digest=state.tensor_layout_digest, target_node=request.target_node,
            affected_digest=owner_affected_digest(current, owner, request.target_node),
            build_step=state.base_state.step)

    def _resolve_candidate_context(self, state, request, delta, *, resolver_supported: bool = True):
        current = self.logical_state_view(state)
        decoded, current, static_error = self._static_candidate_error(state, request, delta, current=current)

        def result(verdict, reason):
            return _D3ResolvedCandidate(D3DependencyCheck(verdict, reason), current, decoded,
                                        delta.payload_sha256, request.request_id, state.state_root)

        if static_error is not None:
            return result(DependencyVerdict.INVALID, static_error)
        if not resolver_supported:
            return result(DependencyVerdict.UNKNOWN, 'authenticated schema-valid resolver result is unsupported')
        header = decoded.header
        histories, _ = normalized_shard_history(current)
        dynamic_checks = (
            (header.owner_version == current.shard_versions[header.owner_shard], 'owner shard version changed'),
            (header.owner_history_digest == histories[header.owner_shard], 'owner ordered history changed'),
            (header.base_model_fingerprint == model_fingerprint(current.shard_models[header.owner_shard]),
             'owner logical model fingerprint changed'),
        )
        for matches, reason in dynamic_checks:
            if not matches:
                return result(DependencyVerdict.INVALID, reason)
        if header.affected_digest != owner_affected_digest(current, header.owner_shard, request.target_node):
            return result(DependencyVerdict.INVALID, 'two-hop affected-node digest changed')
        return result(DependencyVerdict.VALID, 'all owner-shard dependencies match')


def base_service_class(base: type) -> type:
    return type('Base' + base.__name__, (BaseCoordinatorMixin, base), {})


def project_views(service, view, requests) -> tuple:
    """prepare_cold_prefix_views checks, chained through the service's own successor."""
    cp.require_cold_plain(service.backend)
    if not 1 <= len(requests) <= 4 or len({r.target_node for r in requests}) != len(requests):
        raise cp.D3ProtocolError('Cold prefix requires 1..4 unique visible requests')
    views = []
    for request in requests:
        if (request.step != view.step or not 0 <= request.target_node < int(view.data.num_nodes)
                or not bool(view.data.train_mask[request.target_node])
                or request.target_node in view.deleted_nodes):
            raise cp.D3ProtocolError('Cold prefix requires consecutive active train-node deletions')
        views.append(view)
        owner = service.backend.owner_shard(view, request.target_node)
        view = service._logical_successor(view, request, owner, view.shard_models[owner])
    return tuple(views), view
