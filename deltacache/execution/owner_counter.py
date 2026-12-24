"""Minimal owner-version validator on the deployed cold-prefix path.

A candidate is accepted iff its payload hash is intact and its header names
this request (id, target), the owner, the owner's current version and the
constant configuration, context and seed of the current state. Unlike the
prefix/owner_scope validators it does not recompute content digests of the
owner's training inputs, history or deleted prefix. On the registered plain
backend every change of an owner's training input bumps that owner's version,
so decisions coincide with owner_scope (checked by the CPU tests). It is a
timing control; no safety claim is made for other backends.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json

from deltacache.core import cold_prefix as cp
from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache


def resolve_counter(backend, context, current, request, candidate):
    cp.require_cold_plain(backend)
    if (not isinstance(candidate, cp.ColdPrefixCandidate)
            or hashlib.sha256(candidate.header + candidate.model_payload).hexdigest() != candidate.sha256):
        raise cp.D3ProtocolError('Cold candidate payload integrity failure')
    target = request.target_node
    if (request.step != current.step or not 0 <= target < int(current.data.num_nodes)
            or not bool(current.data.train_mask[target]) or target in current.deleted_nodes):
        raise cp.D3ProtocolError('Candidate request does not bind the current active prefix')
    owner = backend.owner_shard(current, target)
    header = json.loads(candidate.header)
    expected = dict(schema=cp.COLD_PREFIX_SCHEMA, backend=backend.d3_backend_name,
        version=backend.d3_backend_version, config=cp.training_config_digest(backend),
        context=asdict(context), request_id=request.request_id, target=target, owner=owner,
        owner_version=current.shard_versions[owner], seed=current.seed,
        seed_namespace=backend.initial_seed_namespace)
    if any(header.get(key) != value for key, value in expected.items()):
        return cp.D3DependencyCheck(cp.DependencyVerdict.INVALID, 'owner version or request binding changed'), None
    try:
        model, = cp.decode_base_models(candidate.model_payload, (current.shard_models[owner],))
    except (cp.D3CanonicalError, TypeError, ValueError) as error:
        raise cp.D3ProtocolError('Cold candidate model payload is malformed') from error
    return cp.D3DependencyCheck(cp.DependencyVerdict.VALID, 'owner version matches'), model


class CounterColdPrefix(TransactionalColdPrefixDeltaCache):
    validator = 'counter'

    def route_prefix_candidate(self, state, request, candidate):
        with self._single_view(state):
            current = self.logical_state_view(state)
            check, model = resolve_counter(self.backend, cp.ColdPrefixContext.from_state(state),
                                           current, request, candidate)
            if check.verdict is not cp.DependencyVerdict.VALID:
                return check, self.apply_fresh(state, request, route=cp.CommitRoute.FRESH_INVALID)
            owner = self.backend.owner_shard(current, request.target_node)
            delta = cp.parameter_delta_from_models(current.shard_models[owner], model,
                                                   self._delta_header(state, current, request, owner))
            return check, self.apply_candidate(state, request, delta)
