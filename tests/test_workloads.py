"""Focused contracts for the Phase 1 formal workload generators."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from deltacache.core.workloads import (
    D3DeletionSchedule,
    D3WorkloadProtocolError,
    canonicalize_undirected_topology,
    generate_d3_deletion_stream,
)


NEW_FORMAL_WORKLOADS = (
    "formal-uniform-owner-quartet-v2",
    "formal-repeated-owner-quartet-v2",
    "formal-community-localized-quartet-v2",
)
STREAM_SEED = 3


@pytest.fixture(scope="module")
def synthetic_graph() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fixed 200-node random graph with a random 20-shard train assignment."""

    rng = np.random.default_rng(20260719)
    node_count = 200
    train_count = 160

    train_mask = np.zeros(node_count, dtype=np.bool_)
    train_mask[:train_count] = True
    shard_assignment = np.full(node_count, -1, dtype=np.int64)
    shard_assignment[:train_count] = rng.integers(
        0,
        20,
        size=train_count,
        dtype=np.int64,
    )

    sources, targets = np.triu_indices(node_count, k=1)
    keep = rng.random(len(sources)) < 0.08
    edge_index = np.vstack((sources[keep], targets[keep])).astype(np.int64)
    assert len(np.unique(shard_assignment[train_mask])) == 20
    return edge_index, train_mask, shard_assignment


def _generate(
    workload: str,
    synthetic_graph: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> D3DeletionSchedule:
    edge_index, train_mask, shard_assignment = synthetic_graph
    return generate_d3_deletion_stream(
        stage="formal",
        dataset="cora",
        workload=workload,
        stream_seed=STREAM_SEED,
        train_mask=train_mask,
        shard_assignment=shard_assignment,
        edge_index=edge_index,
    )


def _owner_recurrence_rate(owners: tuple[int, ...]) -> float:
    repeats = sum(
        owner in owners[max(0, index - 4) : index]
        for index, owner in enumerate(owners[1:], start=1)
    )
    return repeats / (len(owners) - 1)


@pytest.mark.parametrize("workload", NEW_FORMAL_WORKLOADS)
def test_new_workloads_are_unique_active_deterministic_and_digest_stable(
    workload: str,
    synthetic_graph: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    edge_index, train_mask, shard_assignment = synthetic_graph
    first = _generate(workload, synthetic_graph)
    second = generate_d3_deletion_stream(
        stage="formal",
        dataset="cora",
        workload=workload,
        stream_seed=STREAM_SEED,
        train_mask=train_mask.copy(),
        shard_assignment=shard_assignment.copy(),
        edge_index=edge_index.copy(),
    )

    assert first.targets == second.targets
    assert len(first.targets) == len(set(first.targets)) == 64
    assert all(bool(train_mask[node]) for node in first.targets)
    expected_digest = hashlib.sha256(
        np.asarray(first.targets, dtype="<i8").tobytes(order="C")
    ).hexdigest()
    assert first.schedule_digest == second.schedule_digest == expected_digest


def test_repeated_owner_has_high_recurrence_while_uniform_owner_does_not(
    synthetic_graph: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    uniform = _generate("formal-uniform-owner-quartet-v2", synthetic_graph)
    repeated = _generate("formal-repeated-owner-quartet-v2", synthetic_graph)

    assert _owner_recurrence_rate(repeated.owner_shards) > 0.3
    assert _owner_recurrence_rate(uniform.owner_shards) < 0.15


def test_community_workload_switches_between_eight_node_two_hop_segments(
    synthetic_graph: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    edge_index, train_mask, _ = synthetic_graph
    topology = canonicalize_undirected_topology(edge_index, node_count=len(train_mask))
    schedule = _generate("formal-community-localized-quartet-v2", synthetic_graph)

    segments = [schedule.targets[offset : offset + 8] for offset in range(0, 64, 8)]
    assert len(segments) == 8
    assert len({segment[0] for segment in segments}) == 8
    for segment in segments:
        anchor = segment[0]
        distance_one = set(topology.adjacency[anchor])
        distance_two = {
            neighbor
            for node in distance_one
            for neighbor in topology.adjacency[node]
        }
        assert set(segment) <= {anchor} | distance_one | distance_two


@pytest.mark.parametrize("workload", NEW_FORMAL_WORKLOADS)
def test_new_workloads_fail_closed_with_fewer_than_64_train_nodes(
    workload: str,
    synthetic_graph: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    edge_index, _, _ = synthetic_graph
    train_mask = np.zeros(200, dtype=np.bool_)
    train_mask[:63] = True
    shard_assignment = np.full(200, -1, dtype=np.int64)
    shard_assignment[:63] = np.arange(63, dtype=np.int64) % 20

    with pytest.raises(D3WorkloadProtocolError, match="fewer than 64"):
        generate_d3_deletion_stream(
            stage="formal",
            dataset="cora",
            workload=workload,
            stream_seed=STREAM_SEED,
            train_mask=train_mask,
            shard_assignment=shard_assignment,
            edge_index=edge_index,
        )


def test_new_workloads_fail_closed_on_stage_and_locality_drift(
    synthetic_graph: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    edge_index, train_mask, shard_assignment = synthetic_graph
    with pytest.raises(D3WorkloadProtocolError, match="not frozen for pilot"):
        generate_d3_deletion_stream(
            stage="pilot",
            dataset="cora",
            workload="formal-uniform-owner-quartet-v2",
            stream_seed=STREAM_SEED,
            train_mask=train_mask,
            shard_assignment=shard_assignment,
            edge_index=edge_index,
        )

    with pytest.raises(D3WorkloadProtocolError, match="fewer than eight 2-hop segments"):
        generate_d3_deletion_stream(
            stage="formal",
            dataset="cora",
            workload="formal-community-localized-quartet-v2",
            stream_seed=STREAM_SEED,
            train_mask=train_mask,
            shard_assignment=shard_assignment,
            edge_index=np.empty((2, 0), dtype=np.int64),
        )
