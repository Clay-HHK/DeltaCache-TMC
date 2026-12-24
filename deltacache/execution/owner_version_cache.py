"""Experimental owner-counter policy; production validator remains unchanged.

Only the mutable-dependency decision changes. Payload authentication and static
request/backend/layout binding remain shared. The inherited commit composes
the already-resolved delta without calling the production mutable validator.
"""
from deltacache.core.adapter import (
    D3DependencyCheck, DependencyVerdict, GraphAwareDeltaCache, _D3ResolvedCandidate,
)


class OwnerVersionCache(GraphAwareDeltaCache):
    def _resolve_candidate_context(self, state, request, delta, *, resolver_supported=True):
        decoded, current, error = self._static_candidate_error(state, request, delta)
        if error is not None:
            check = D3DependencyCheck(DependencyVerdict.INVALID, error)
        elif not resolver_supported:
            check = D3DependencyCheck(DependencyVerdict.UNKNOWN, "owner-counter resolver unsupported")
        elif decoded.header.owner_version != current.shard_versions[decoded.header.owner_shard]:
            check = D3DependencyCheck(DependencyVerdict.INVALID, "owner shard version changed")
        else:
            check = D3DependencyCheck(DependencyVerdict.VALID, "target-owner counter unchanged")
        return _D3ResolvedCandidate(check, current, decoded, delta.payload_sha256,
                                    request.request_id, state.state_root)
