"""Opt-in transaction-local views and variable admission windows for cold D3.

The base state/model immutability contract is unchanged. A view is retained only
during one synchronous apply/route call; no view survives a commit, exception,
fork or external call. Dependency checks still inspect actual current bytes.
Scheduling windows are independent of D3's four-commit checkpoint cadence.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Sequence

from .adapter import D3ProtocolError
from .cold_prefix import ColdPrefixDeltaCache, prepare_cold_prefix_views


class TransactionalColdPrefixDeltaCache(ColdPrefixDeltaCache):
    algorithm_version = 'deltacache-cold-prefix-transactional/v3'

    def __init__(self, backend: object, *, auto_publish_query_cache: bool = True,
                 reuse_commit_view: bool = True) -> None:
        self.reuse_commit_view = reuse_commit_view
        self._transaction_state = None
        self._transaction_view = None
        super().__init__(backend, auto_publish_query_cache=auto_publish_query_cache)

    def logical_state_view(self, state: object) -> object:
        if self._transaction_state is not None and self._transaction_state is state:
            return self._transaction_view
        return super().logical_state_view(state)

    @contextmanager
    def _single_view(self, state: object):
        if self._transaction_state is not None:
            raise D3ProtocolError('Cold commit context cannot be re-entered')
        if self.reuse_commit_view:
            view = super().logical_state_view(state)
            self._transaction_state, self._transaction_view = state, view
        try:
            yield
        finally:
            self._transaction_state = self._transaction_view = None

    def apply_prefix_candidate(self, state, request, candidate):
        with self._single_view(state):
            return super().apply_prefix_candidate(state, request, candidate)

    def route_prefix_candidate(self, state, request, candidate):
        with self._single_view(state):
            return super().route_prefix_candidate(state, request, candidate)

    def prepare_visible_batch(self, state: object, requests: Sequence,
                              *, window: int) -> tuple:
        if (isinstance(window, bool) or not isinstance(window, int) or window < 1
                or not 1 <= len(requests) <= window
                or len({r.target_node for r in requests}) != len(requests)):
            raise D3ProtocolError('Visible batch must contain 1..window unique requests')
        view = self.logical_state_view(state)
        views = []
        for offset in range(0, len(requests), 4):
            chunk = requests[offset:offset + 4]
            projected = prepare_cold_prefix_views(self.backend, view, chunk)
            views.extend(projected)
            if offset + 4 < len(requests):
                last, request = projected[-1], chunk[-1]
                owner = self.backend.owner_shard(last, request.target_node)
                view = self._logical_successor(last, request, owner,
                                              last.shard_models[owner])
        return tuple(views)
