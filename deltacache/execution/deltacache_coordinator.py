"""DeltaCache coordinator with incremental bookkeeping, on top of coordinator_base.

1. Logical view reuse. States are immutable, so the view built for a state is
   reused by every later request on that state (route, apply, fold).
2. Lazy flattening. The flat parameter vector is only needed by output
   comparisons, so it is computed on first access and never on the commit path.
3. Incremental identity. Models that are the same objects with unchanged tensor
   versions keep their fingerprints; only changed models are hashed and checked.
4. Resident digests. Features and labels reuse their digest while the tensor
   object and its version counter are unchanged. Version counters miss writes
   through .data or NumPy views, so every fold re-verifies both tensors byte for
   byte against the recorded digests and fails closed.
All committed, served and hashed values equal those of coordinator_base.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from deltacache.execution import coordinator_base as fast_paths
from deltacache.core.adapter import (D3BaseIdentity, D3DeltaCacheState, D3ProtocolError,
                                                _immutable_backend_payload)
from deltacache.core.canonical import (encode_base_models, immutable_float32_payload_digest,
                                                  model_fingerprint, tensor_layout_digest)
from deltacache.state.graph_ops import flatten_parameters
from deltacache.state.outputs import PredictionOutput

VIEW_MEMO = 3
STATIC_ROLES = ('x', 'y')


def _versions(model) -> tuple:
    return tuple(int(tensor._version) for _, tensor in sorted(model.state_dict().items()))


class DeltaCacheTensorDigests(fast_paths.FastExactTensorDigests):
    """Exact digests plus an identity fast path for unchanged tensor objects."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.identity: dict = {}
        self.identity_hits = 0

    def digest(self, role, tensor: torch.Tensor) -> str:
        known = self.identity.get(role)
        if (known is not None and known[0] is tensor and known[1] == tensor._version
                and known[2] == (tensor.dtype, tuple(tensor.shape))):
            self.identity_hits += 1
            return known[3]
        result = super().digest(role, tensor)
        self.identity[role] = (tensor, tensor._version, (tensor.dtype, tuple(tensor.shape)), result)
        return result

    def verify_bytes(self, role, tensor: torch.Tensor) -> None:
        """Full byte comparison against the digest the identity path has been returning."""
        known = self.identity.get(role)
        if known is None or known[0] is not tensor:
            return
        if super().digest(role, tensor) != known[3]:
            raise D3ProtocolError(f'Static input {role!r} changed in place without a version bump')


class LazyParameterOutput(PredictionOutput):
    """PredictionOutput whose flat parameter vector is built on first access (same values)."""

    def __init__(self, probabilities, eval_mask, accuracy, models) -> None:
        object.__setattr__(self, 'probabilities', probabilities)
        object.__setattr__(self, 'eval_mask', eval_mask)
        object.__setattr__(self, 'accuracy', accuracy)
        object.__setattr__(self, '_models', tuple(models))
        object.__setattr__(self, '_flat', None)
        if probabilities.ndim != 2:
            raise ValueError('probabilities must have shape (num_nodes, num_classes)')
        if eval_mask.ndim != 1 or len(eval_mask) != len(probabilities):
            raise ValueError('eval_mask must match the probability rows')
        if not torch.isfinite(torch.from_numpy(probabilities)).all() or not torch.isfinite(torch.tensor(accuracy)):
            raise ValueError('backend output must contain only finite values')

    @property
    def parameters(self):
        if self._flat is None:
            flat = torch.cat([flatten_parameters(model) for model in self._models]).numpy()
            if not torch.isfinite(torch.from_numpy(flat)).all():
                raise ValueError('backend output must contain only finite values')
            object.__setattr__(self, '_flat', flat)
        return self._flat


class DeltaCacheOwnerPredictionCache(fast_paths.FastOwnerPredictionCache):
    def output(self, state: object) -> PredictionOutput:
        backend = self.backend
        assignment = state.shard_assignment.detach().cpu()
        test_mask = state.data.test_mask.detach().cpu()
        edges = state.data.edge_index.detach().cpu()
        digests = fast_paths.backend_digests(backend)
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
        return LazyParameterOutput(probabilities.numpy(), eval_mask.numpy(), accuracy, models)


def deltacache_pack_cold_view(backend: object, view):
    """Compact view; x/y identical to the resident tensors skip the byte comparison."""
    fast_paths.cp.require_cold_plain(backend)
    cache = fast_paths.backend_digests(backend)
    static, overrides = {}, {}
    for name in STATIC_ROLES:
        value, resident = getattr(view.data, name), getattr(backend._data, name)
        static[name] = cache.digest(name, value)
        if value is not resident and not fast_paths.same_tensor_bytes(value, resident):
            overrides[name] = value.detach().cpu()
    return fast_paths.CompactColdView(
        state_fields={f.name: getattr(view, f.name) for f in fast_paths.fields(fast_paths.GraphEraserState)
                      if f.name not in ('data', 'shard_models')},
        data_fields={name: value for name, value in view.data.to_dict().items() if name not in STATIC_ROLES},
        static_digests=static, static_overrides=overrides, model_count=len(view.shard_models))


class DeltaCacheCoordinatorMixin(fast_paths.BaseCoordinatorMixin):
    """Mix in before a TransactionalColdPrefixDeltaCache subclass (method arm only)."""
    coordinator = 'deltacache'

    def _memo_view(self, state):
        memo = self.__dict__.setdefault('_deltacache_views', [])
        for known, view in memo:
            if known is state:
                return view
        view = super().logical_state_view(state)
        memo.append((state, view))
        del memo[:-VIEW_MEMO]
        return view

    def logical_state_view(self, state):
        if self._transaction_state is not None and self._transaction_state is state:
            return self._transaction_view
        return self._memo_view(state)

    @contextmanager
    def _single_view(self, state):
        if self._transaction_state is not None:
            raise D3ProtocolError('Cold commit context cannot be re-entered')
        self._transaction_state, self._transaction_view = state, self._memo_view(state)
        try:
            yield
        finally:
            self._transaction_state = self._transaction_view = None

    def fold(self, state):
        if len(state.overlays) != 4 or state.base_state.step % 4 != 0:
            raise D3ProtocolError('D3 fold requires exactly four committed live overlays')
        digests = fast_paths.backend_digests(self.backend)
        for name in STATIC_ROLES:
            verify = getattr(digests, 'verify_bytes', None)
            if verify is not None:
                verify(name, getattr(self.logical_state_view(state).data, name))
        materialized = self.logical_state_view(state)
        previous, old_models = state.base_identity, state.base_state.shard_models
        models = materialized.shard_models
        fingerprints, changed = [], []
        for index, model in enumerate(models):
            if (previous is not None and model is old_models[index]
                    and previous.model_object_ids[index] == id(model)
                    and previous.model_tensor_versions[index] == _versions(model)):
                fingerprints.append(previous.model_fingerprints[index])
                continue
            if tensor_layout_digest(model.state_dict()) != state.tensor_layout_digest:
                raise ValueError('D3 shard tensor layouts are not identical')
            fingerprints.append(model_fingerprint(model))
            changed.append(model)
        payload = _immutable_backend_payload(materialized)
        assignment = materialized.shard_assignment
        identity = D3BaseIdentity(
            model_object_ids=tuple(id(model) for model in models),
            model_tensor_versions=tuple(_versions(model) for model in models),
            model_fingerprints=tuple(fingerprints),
            partition_object_id=id(assignment), partition_tensor_version=int(assignment._version),
            partition_digest=state.partition_digest,
            immutable_payload_object_id=None if payload is None else id(payload),
            immutable_payload_tensor_version=None if payload is None else int(payload._version),
            immutable_payload_digest=None if payload is None else immutable_float32_payload_digest(payload))
        folded = D3DeltaCacheState(
            base_state=materialized, overlays=(), checkpoint_generation=state.checkpoint_generation + 1,
            committed_deletions=state.committed_deletions, route_history=state.route_history,
            config_digest=state.config_digest, dataset_sha256=state.dataset_sha256,
            partition_digest=state.partition_digest, tensor_layout_digest=state.tensor_layout_digest,
            backend_name=state.backend_name, backend_version=state.backend_version, base_identity=identity)
        cached = state.query_cache.lookup(state.state_root)
        if cached is not None:
            folded.query_cache.store(folded.state_root, cached)
        # Unchanged models were encode-validated at an earlier fold; validate the changed ones.
        if changed:
            encode_base_models(tuple(changed))
        folded.represented_state_object()
        return folded


def deltacache_service_class(base: type) -> type:
    return type('DELTACACHE' + base.__name__, (DeltaCacheCoordinatorMixin, base), {})


def install(backend: object, transport_backend: object) -> None:
    """Per-run caches for deltacache (after reset_prediction_cache); values are unchanged."""
    backend._cold_tensor_digests = DeltaCacheTensorDigests()
    transport_backend._cold_tensor_digests = DeltaCacheTensorDigests()
    if backend.config.reuse_owner_predictions:
        backend._owner_prediction_cache = DeltaCacheOwnerPredictionCache(backend)
