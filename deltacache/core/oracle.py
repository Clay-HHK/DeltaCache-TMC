"""Type-separated same-backend Fresh oracles for DeltaCache D3."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from deltacache.state.backends.grapheraser import (
    GraphEraserState,
    normalized_shard_history,
)
from deltacache.state.contracts import DeletionRequest
from deltacache.state.outputs import PredictionOutput

from .adapter import D3DeltaCacheState, D3ProtocolError, D3QueryResult
from .capabilities import D3GraphBackend, validate_d3_backend
from .canonical import (
    canonical_json_bytes,
    model_fingerprint,
    parent_structure_digest,
    probability_output_sha256,
    selected_node_sha256,
)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def backend_state_fingerprint(state: GraphEraserState) -> str:
    """Bind a Fresh state without using legacy replacement-artifact identity."""

    histories, sequences = normalized_shard_history(state)
    data = state.data
    payload = {
        "dataset": state.dataset,
        "deleted_nodes": list(state.deleted_nodes),
        "edge_index_sha256": _tensor_sha256(data.edge_index),
        "graph_version": state.graph_version,
        "history_digests": list(histories),
        "history_sequences": list(sequences),
        "model_fingerprints": [model_fingerprint(model) for model in state.shard_models],
        "model_version": state.model_version,
        "partition_digest": parent_structure_digest(
            state.shard_assignment,
            getattr(state, "frozen_optimal_weights", None),
        ),
        "step": state.step,
        "stream_id": state.stream_id,
        "test_mask_sha256": _tensor_sha256(data.test_mask),
        "train_mask_sha256": _tensor_sha256(data.train_mask),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


@dataclass(frozen=True)
class LocalFreshObservation:
    """One-step current-state gold; never a cumulative lifecycle arm."""

    pre_state_fingerprint: str
    request: DeletionRequest
    output: PredictionOutput
    next_state: GraphEraserState
    next_state_fingerprint: str
    query_outputs: tuple[D3QueryResult, ...]


@dataclass(frozen=True)
class CumulativeFreshRun:
    """Independent all-Fresh prefix trajectory from the initial parent."""

    initial_state_fingerprint: str
    requests: tuple[DeletionRequest, ...]
    outputs_by_prefix: tuple[PredictionOutput, ...]
    states_by_prefix: tuple[GraphEraserState, ...]
    state_fingerprints_by_prefix: tuple[str, ...]
    query_outputs_by_prefix: tuple[tuple[D3QueryResult, ...], ...]


class MatchedFreshOracle:
    def __init__(self, backend: D3GraphBackend) -> None:
        self.backend_descriptor = validate_d3_backend(backend)
        self.backend = backend

    def _logical_state(
        self,
        state: D3DeltaCacheState | GraphEraserState,
    ) -> GraphEraserState:
        if isinstance(state, D3DeltaCacheState):
            if (
                state.backend_name,
                state.backend_version,
            ) != self.backend_descriptor.identity:
                raise D3ProtocolError("Fresh oracle state backend identity mismatch")
            return state.materialize_backend_state()
        if isinstance(state, GraphEraserState):
            return copy.deepcopy(state)
        raise TypeError("Fresh oracle state must be D3DeltaCacheState or GraphEraserState")

    def _query_fresh_state(
        self,
        state: GraphEraserState,
        node_ids: np.ndarray | torch.Tensor,
    ) -> D3QueryResult:
        if isinstance(node_ids, torch.Tensor):
            if node_ids.device.type != "cpu" or node_ids.dtype is not torch.int64:
                raise D3ProtocolError("Fresh query nodes must be CPU int64")
            nodes = node_ids.detach().contiguous().numpy().copy()
        else:
            nodes = np.asarray(node_ids)
            if nodes.dtype != np.dtype(np.int64):
                raise D3ProtocolError("Fresh query nodes must already be NumPy int64")
            nodes = np.ascontiguousarray(nodes).copy()
        if nodes.shape != (32,) or len(set(int(node) for node in nodes)) != 32:
            raise D3ProtocolError("Fresh query must contain 32 distinct nodes")
        test_mask = state.data.test_mask.detach().cpu().numpy()
        if np.any(nodes < 0) or np.any(nodes >= len(test_mask)) or not np.all(test_mask[nodes]):
            raise D3ProtocolError("Fresh query nodes must be retained test nodes")
        full = self.backend.ensemble_output(copy.deepcopy(state))
        probabilities = np.ascontiguousarray(full.probabilities[nodes])
        if probabilities.dtype != np.dtype(np.float32):
            raise D3ProtocolError("Fresh query probabilities lost float32 dtype")
        return D3QueryResult(
            node_ids=nodes,
            probabilities=probabilities,
            selected_node_sha256=selected_node_sha256(nodes),
            output_sha256=probability_output_sha256(probabilities, expected_rows=32),
        )

    def one_step(
        self,
        current_state: D3DeltaCacheState | GraphEraserState,
        request: DeletionRequest,
        *,
        query_batches: Sequence[np.ndarray | torch.Tensor] = (),
    ) -> LocalFreshObservation:
        pre_state = self._logical_state(current_state)
        if request.step != pre_state.step:
            raise D3ProtocolError("local Fresh request does not match the current step")
        pre_fingerprint = backend_state_fingerprint(pre_state)
        transition = self.backend.fresh_unlearn(self.backend.clone_state(pre_state), request)
        queries = tuple(
            self._query_fresh_state(transition.next_state, batch) for batch in query_batches
        )
        return LocalFreshObservation(
            pre_state_fingerprint=pre_fingerprint,
            request=request,
            output=transition.output,
            next_state=transition.next_state,
            next_state_fingerprint=backend_state_fingerprint(transition.next_state),
            query_outputs=queries,
        )

    def run_cumulative(
        self,
        initial_parent: D3DeltaCacheState | GraphEraserState,
        requests: Sequence[DeletionRequest],
        *,
        query_batches_by_step: Mapping[int, Sequence[np.ndarray | torch.Tensor]] | None = None,
    ) -> CumulativeFreshRun:
        state = self._logical_state(initial_parent)
        initial_fingerprint = backend_state_fingerprint(state)
        outputs: list[PredictionOutput] = []
        states: list[GraphEraserState] = []
        fingerprints: list[str] = []
        query_outputs: list[tuple[D3QueryResult, ...]] = []
        schedule = query_batches_by_step or {}
        canonical_requests = tuple(requests)
        for request in canonical_requests:
            if request.step != state.step:
                raise D3ProtocolError("cumulative Fresh request steps are not canonical")
            transition = self.backend.fresh_unlearn(self.backend.clone_state(state), request)
            state = transition.next_state
            outputs.append(transition.output)
            states.append(copy.deepcopy(state))
            fingerprints.append(backend_state_fingerprint(state))
            query_outputs.append(
                tuple(
                    self._query_fresh_state(state, batch)
                    for batch in schedule.get(request.step, ())
                )
            )
        return CumulativeFreshRun(
            initial_state_fingerprint=initial_fingerprint,
            requests=canonical_requests,
            outputs_by_prefix=tuple(outputs),
            states_by_prefix=tuple(states),
            state_fingerprints_by_prefix=tuple(fingerprints),
            query_outputs_by_prefix=tuple(query_outputs),
        )


def create_matched_fresh_oracle(
    backend: D3GraphBackend,
) -> MatchedFreshOracle:
    return MatchedFreshOracle(backend)


__all__ = [
    "CumulativeFreshRun",
    "LocalFreshObservation",
    "MatchedFreshOracle",
    "backend_state_fingerprint",
    "create_matched_fresh_oracle",
]
