"""Deterministic workload and query machinery for DeltaCache D3.

This module implements only preregistered, data-independent generation.  It
does not load datasets, models, certificates, gold labels, or empirical
artifacts.  Callers must authenticate those inputs before invoking these
helpers and must pass only the returned targets/query node ids to execution.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final

import numpy as np

D3_PARENT_D2_CANONICAL_MANIFEST_HASH: Final = (
    "75fdd7099da90375cc35b5681cfcb5841989d64b9f72db2cf2498d4ef8159eeb"
)
D3_DATASETS: Final = ("cora", "pubmed")
D3_DELETIONS_PER_STREAM: Final = 64
D3_REQUEST_BATCH_SIZE: Final = 4
D3_QUERY_BATCH_SIZE: Final = 32
D3_SHARD_COUNT: Final = 20

D3_WORKLOAD_RNG_DOMAIN: Final = "deltacache-d3-workload/v1"
D3_QUERY_RNG_DOMAIN: Final = "deltacache-d3-query/v1"
D3_FORMAL_SAFETY_STREAM_DOMAIN: Final = "deltacache-d3-formal-safety-stream/v1"

D3_STAGE_WORKLOAD_SEEDS: Final = {
    "calibration": 2128364075,
    "pilot": 2064961598,
    "formal": 448391892,
    "formal_safety": 1937256525,
}
D3_STAGE_WORKLOADS: Final = {
    "calibration": (
        "cal-uniform-quartet-v1",
        "cal-two-hop-localized-quartet-v1",
        "cal-mixed-cross-same-shard-quartet-v1",
        "cal-concentrated-owner-shard-quartet-v1",
    ),
    "pilot": (
        "pilot-degree-weighted-quartet-v1",
        "pilot-mixed-cross-same-shard-quartet-v1",
    ),
    "formal": (
        "formal-degree-weighted-quartet-v1",
        "formal-mixed-cross-same-shard-quartet-v1",
        "formal-uniform-owner-quartet-v2",
        "formal-repeated-owner-quartet-v2",
        "formal-community-localized-quartet-v2",
    ),
    "formal_safety": (
        "formal-safety-uniform-three-owner-quartet-v1",
        "formal-safety-degree-three-owner-quartet-v1",
    ),
}
D3_STAGE_QUERY_RATIOS: Final = {
    "calibration": (1,),
    "pilot": (1, 10),
    "formal": (1, 10),
    "formal_safety": (1,),
}

FORMAL_SAFETY_STREAM_VECTOR_SHA256: Final = {
    "cora": "599022e00967c71e1d4bb57ff55daf2cf783689b4168d3c8e1ceed305d0d1d66",
    "pubmed": "cad52b0da9b7cee0441526e45f880738bca0bcc4fa8ae02482ee03fac3a1d67a",
}
FORMAL_SAFETY_STREAM_VECTORS_COMBINED_SHA256: Final = (
    "f5349cb3661b78f1a352ff7c75d6ace33acef78e7aa538d7bd675eec8167ed5c"
)

CANONICAL_TOPOLOGY_IDENTITY: Final = "canonical-undirected-simple-edge-list/v1"
CANONICAL_TOPOLOGY_DIGEST_IDENTITY: Final = "sha256_little_endian_int64_edge_pair_bytes"
SCHEDULE_DIGEST_IDENTITY: Final = "sha256_little_endian_int64_target_bytes"
QUERY_BATCH_DIGEST_IDENTITY: Final = "sha256_D3QNODES1_nul_u64be_count_int64le_nodes/v1"
QUERY_NODE_HASH_MAGIC: Final = b"D3QNODES1\x00"


class D3WorkloadProtocolError(ValueError):
    """Fail-closed violation of a frozen D3 workload/query rule."""


@dataclass(frozen=True)
class CanonicalTopology:
    """Canonical simple undirected topology used only during generation."""

    identity: str
    node_count: int
    edge_pairs: tuple[tuple[int, int], ...]
    adjacency: tuple[tuple[int, ...], ...]
    digest: str
    digest_identity: str


@dataclass(frozen=True)
class D3DeletionSchedule:
    """A complete ordered deletion stream plus non-model audit metadata."""

    stage: str
    dataset: str
    workload: str
    stream_seed: int
    workload_rng_seed: int
    targets: tuple[int, ...]
    owner_shards: tuple[int, ...]
    batches: tuple[tuple[int, int, int, int], ...]
    expected_routes: tuple[str, ...]
    expected_admission_count: int
    schedule_digest: str
    topology_digest: str


@dataclass(frozen=True)
class D3QuerySchedule:
    """Ordered query draws; selected ids are intentionally not sorted."""

    stage: str
    dataset: str
    workload: str
    query_delete_ratio: int
    model_seed: int
    stream_seed: int
    query_rng_seed: int
    steps: tuple[tuple[tuple[int, ...], ...], ...]
    batch_hashes: tuple[tuple[str, ...], ...]


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _int64_le_bytes(value: object) -> bytes:
    array = np.ascontiguousarray(np.asarray(value, dtype=np.int64)).astype("<i8", copy=False)
    return array.tobytes(order="C")


def canonical_query_node_vector_hash(selected_nodes: object) -> str:
    """Hash one frozen 32-node query vector in exact returned order."""

    raw = np.asarray(selected_nodes)
    if raw.ndim != 1 or raw.dtype.kind not in {"i", "u"} or len(raw) != D3_QUERY_BATCH_SIZE:
        raise D3WorkloadProtocolError(
            "query node vector must contain exactly 32 ordered integer node ids"
        )
    if raw.dtype.kind == "u" and raw.size and int(raw.max()) > np.iinfo(np.int64).max:
        raise D3WorkloadProtocolError("query node id cannot be represented as signed int64")
    nodes = np.asarray(raw, dtype=np.int64)
    if nodes.size and int(nodes.min()) < 0:
        raise D3WorkloadProtocolError("query node ids must be non-negative")
    payload = (
        QUERY_NODE_HASH_MAGIC + len(nodes).to_bytes(8, "big", signed=False) + _int64_le_bytes(nodes)
    )
    return _sha256(payload)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _require_plain_int(value: object, *, label: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise D3WorkloadProtocolError(f"{label} must be an integer")
    result = int(value)
    if not minimum <= result <= maximum:
        raise D3WorkloadProtocolError(f"{label} is outside [{minimum},{maximum}]")
    return result


def _as_cpu_int64_edge_index(edge_index: object) -> np.ndarray:
    value = edge_index
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[0] != 2:
        raise D3WorkloadProtocolError("edge_index must have PyG shape [2,E]")
    if raw.dtype.kind == "c":
        raise D3WorkloadProtocolError("edge_index contains non-integral values")
    if raw.dtype.kind == "f":
        if not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
            raise D3WorkloadProtocolError("edge_index contains non-integral values")
    if raw.dtype.kind == "u" and raw.size and int(raw.max()) > np.iinfo(np.int64).max:
        raise D3WorkloadProtocolError("edge_index cannot be represented as int64")
    try:
        return np.asarray(raw, dtype=np.int64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise D3WorkloadProtocolError("edge_index cannot be represented as int64") from exc


def canonicalize_undirected_topology(
    edge_index: object,
    *,
    node_count: int,
) -> CanonicalTopology:
    """Remove loops, canonicalize directions, sort, and deduplicate edges."""

    count = _require_plain_int(
        node_count, label="node_count", minimum=1, maximum=np.iinfo(np.int64).max
    )
    edges = _as_cpu_int64_edge_index(edge_index)
    if edges.size and (int(edges.min()) < 0 or int(edges.max()) >= count):
        raise D3WorkloadProtocolError("edge_index contains a node outside node_count")

    low = np.minimum(edges[0], edges[1])
    high = np.maximum(edges[0], edges[1])
    keep = low != high
    if np.any(keep):
        pairs = np.stack((low[keep], high[keep]), axis=1).astype(np.int64, copy=False)
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs = pairs[order]
        unique = np.ones(len(pairs), dtype=np.bool_)
        if len(pairs) > 1:
            unique[1:] = np.any(pairs[1:] != pairs[:-1], axis=1)
        pairs = np.ascontiguousarray(pairs[unique], dtype=np.int64)
    else:
        pairs = np.empty((0, 2), dtype=np.int64)

    adjacency_lists: list[list[int]] = [[] for _ in range(count)]
    for left_raw, right_raw in pairs:
        left, right = int(left_raw), int(right_raw)
        adjacency_lists[left].append(right)
        adjacency_lists[right].append(left)
    return CanonicalTopology(
        identity=CANONICAL_TOPOLOGY_IDENTITY,
        node_count=count,
        edge_pairs=tuple((int(left), int(right)) for left, right in pairs),
        adjacency=tuple(tuple(neighbors) for neighbors in adjacency_lists),
        digest=_sha256(_int64_le_bytes(pairs)),
        digest_identity=CANONICAL_TOPOLOGY_DIGEST_IDENTITY,
    )


def _validate_stage_dataset_workload(stage: str, dataset: str, workload: str) -> None:
    if stage not in D3_STAGE_WORKLOADS:
        raise D3WorkloadProtocolError(f"unsupported D3 stage: {stage}")
    if dataset not in D3_DATASETS:
        raise D3WorkloadProtocolError(f"unsupported D3 dataset: {dataset}")
    if workload not in D3_STAGE_WORKLOADS[stage]:
        raise D3WorkloadProtocolError(f"workload {workload!r} is not frozen for {stage}")


def derive_workload_rng_seed(
    *,
    stage: str,
    dataset: str,
    workload: str,
    stream_seed: int,
) -> int:
    """Derive the exact PCG64 workload seed from frozen UTF-8 material."""

    _validate_stage_dataset_workload(stage, dataset, workload)
    stream = _require_plain_int(stream_seed, label="stream_seed", minimum=0, maximum=(1 << 64) - 1)
    material = (
        f"{D3_WORKLOAD_RNG_DOMAIN}|{stage}|{D3_STAGE_WORKLOAD_SEEDS[stage]}|"
        f"{dataset}|{workload}|{stream}"
    )
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def derive_formal_safety_stream_seed(dataset: str, global_cluster_index: int) -> int:
    """Derive one dataset-scoped formal-safety u64 stream seed."""

    if dataset not in D3_DATASETS:
        raise D3WorkloadProtocolError(f"unsupported D3 dataset: {dataset}")
    index = _require_plain_int(
        global_cluster_index, label="global_cluster_index", minimum=0, maximum=299
    )
    material = (
        f"{D3_FORMAL_SAFETY_STREAM_DOMAIN}|{D3_PARENT_D2_CANONICAL_MANIFEST_HASH}|{dataset}|{index}"
    )
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def formal_safety_stream_seed_vector(dataset: str) -> tuple[int, ...]:
    """Return the frozen 300-seed vector for one dataset."""

    return tuple(derive_formal_safety_stream_seed(dataset, index) for index in range(300))


def formal_safety_stream_seed_vector_sha256(dataset: str) -> str:
    """Hash the compact JSON unsigned-decimal vector bytes."""

    return _sha256(_canonical_json_bytes(list(formal_safety_stream_seed_vector(dataset))))


def formal_safety_stream_vectors_combined_sha256() -> str:
    """Hash the sorted-key compact JSON map of both full seed vectors."""

    vectors = {dataset: list(formal_safety_stream_seed_vector(dataset)) for dataset in D3_DATASETS}
    return _sha256(_canonical_json_bytes(vectors))


def assert_formal_safety_seed_known_vectors() -> None:
    """Fail closed if any seed/domain/encoding byte has drifted."""

    for dataset, expected in FORMAL_SAFETY_STREAM_VECTOR_SHA256.items():
        actual = formal_safety_stream_seed_vector_sha256(dataset)
        if actual != expected:
            raise D3WorkloadProtocolError(
                f"formal-safety {dataset} seed-vector hash drifted: {actual}"
            )
    combined = formal_safety_stream_vectors_combined_sha256()
    if combined != FORMAL_SAFETY_STREAM_VECTORS_COMBINED_SHA256:
        raise D3WorkloadProtocolError(
            f"formal-safety combined seed-vector hash drifted: {combined}"
        )


def _validated_graph_inputs(
    *,
    train_mask: object,
    shard_assignment: object,
    topology: CanonicalTopology,
    deletions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.asarray(train_mask)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise D3WorkloadProtocolError("train_mask must be a one-dimensional bool array")
    if len(mask) != topology.node_count:
        raise D3WorkloadProtocolError("train_mask and topology are not aligned")
    if (
        isinstance(deletions, bool)
        or not isinstance(deletions, (int, np.integer))
        or int(deletions) != D3_DELETIONS_PER_STREAM
    ):
        raise D3WorkloadProtocolError("D3 deletion count must remain exactly 64")

    assignment = np.asarray(shard_assignment)
    if assignment.shape != mask.shape or assignment.dtype != np.int64:
        raise D3WorkloadProtocolError("shard_assignment must be aligned signed int64")
    if np.any(assignment[~mask] != -1):
        raise D3WorkloadProtocolError("every non-train node must have shard assignment -1")
    train_assignment = assignment[mask]
    if np.any(train_assignment < 0) or np.any(train_assignment >= D3_SHARD_COUNT):
        raise D3WorkloadProtocolError("train shard assignment must be in 0..19")
    eligible = np.flatnonzero(mask).astype(np.int64, copy=False)
    if len(eligible) < D3_DELETIONS_PER_STREAM:
        raise D3WorkloadProtocolError(
            "INVALID_PROTOCOL: fewer than 64 active train nodes; no fallback"
        )
    return mask, assignment, eligible


def _select_three_owner_shards(
    *,
    eligible: np.ndarray,
    assignment: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    shard_order = tuple(int(value) for value in rng.permutation(D3_SHARD_COUNT))
    shard_nodes = {
        shard: np.asarray(eligible[assignment[eligible] == shard], dtype=np.int64)
        for shard in range(D3_SHARD_COUNT)
    }
    a_position = next(
        (position for position, shard in enumerate(shard_order) if len(shard_nodes[shard]) >= 32),
        None,
    )
    if a_position is None:
        raise D3WorkloadProtocolError("INVALID_PROTOCOL: no shard has 32 active train nodes")
    shard_a = shard_order[a_position]
    later = [
        shard
        for shard in shard_order[a_position + 1 :]
        if shard != shard_a and len(shard_nodes[shard]) >= 16
    ]
    if len(later) < 2:
        raise D3WorkloadProtocolError(
            "INVALID_PROTOCOL: fewer than two later shards have 16 active train nodes"
        )
    shard_b, shard_c = later[:2]
    return (
        shard_a,
        shard_b,
        shard_c,
        shard_nodes[shard_a],
        shard_nodes[shard_b],
        shard_nodes[shard_c],
    )


def _three_owner_targets(
    *,
    eligible: np.ndarray,
    assignment: np.ndarray,
    topology: CanonicalTopology,
    rng: np.random.Generator,
    degree_weighted: bool,
) -> tuple[int, ...]:
    _, _, _, nodes_a, nodes_b, nodes_c = _select_three_owner_shards(
        eligible=eligible, assignment=assignment, rng=rng
    )

    def ordered(nodes: np.ndarray) -> np.ndarray:
        if not degree_weighted:
            return np.asarray(rng.permutation(nodes), dtype=np.int64)
        uniforms = rng.random(len(nodes))
        degrees = np.fromiter(
            (len(topology.adjacency[int(node)]) for node in nodes),
            dtype=np.float64,
            count=len(nodes),
        )
        keys = -np.log(np.maximum(uniforms, np.nextafter(0.0, 1.0))) / (degrees + 1.0)
        return np.asarray(nodes[np.lexsort((nodes, keys))], dtype=np.int64)

    queue_a, queue_b, queue_c = ordered(nodes_a), ordered(nodes_b), ordered(nodes_c)
    result: list[int] = []
    for index in range(16):
        result.extend(
            (
                int(queue_a[2 * index]),
                int(queue_b[index]),
                int(queue_c[index]),
                int(queue_a[2 * index + 1]),
            )
        )
    return tuple(result)


def _degree_weighted_targets(
    *,
    eligible: np.ndarray,
    topology: CanonicalTopology,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    uniforms = rng.random(len(eligible))
    degrees = np.fromiter(
        (len(topology.adjacency[int(node)]) for node in eligible),
        dtype=np.float64,
        count=len(eligible),
    )
    keys = -np.log(np.maximum(uniforms, np.nextafter(0.0, 1.0))) / (degrees + 1.0)
    order = np.lexsort((eligible, keys))
    return tuple(int(node) for node in eligible[order[:D3_DELETIONS_PER_STREAM]])


def _two_hop_targets(
    *,
    eligible: np.ndarray,
    train_mask: np.ndarray,
    topology: CanonicalTopology,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    selected: list[int] = []
    seen: set[int] = set()
    for raw_anchor in rng.permutation(eligible):
        anchor = int(raw_anchor)
        distance_one = {
            node for node in topology.adjacency[anchor] if bool(train_mask[node]) and node != anchor
        }
        distance_two: set[int] = set()
        for node in distance_one:
            for neighbor in topology.adjacency[node]:
                if (
                    bool(train_mask[neighbor])
                    and neighbor != anchor
                    and neighbor not in distance_one
                ):
                    distance_two.add(neighbor)
        for distance_nodes in ((anchor,), tuple(sorted(distance_one)), tuple(sorted(distance_two))):
            for node in distance_nodes:
                if node not in seen:
                    seen.add(node)
                    selected.append(node)
                    if len(selected) == D3_DELETIONS_PER_STREAM:
                        return tuple(selected)
    raise D3WorkloadProtocolError(
        "INVALID_PROTOCOL: two-hop generator produced fewer than 64 unique nodes"
    )


def _owner_node_queues(
    *,
    eligible: np.ndarray,
    assignment: np.ndarray,
    rng: np.random.Generator,
) -> dict[int, list[int]]:
    queues: dict[int, list[int]] = {}
    for raw_owner in np.unique(assignment[eligible]):
        owner = int(raw_owner)
        nodes = eligible[assignment[eligible] == owner]
        queues[owner] = [int(node) for node in rng.permutation(nodes)]
    return queues


def _uniform_nonempty_owner(
    *,
    queues: dict[int, list[int]],
    rng: np.random.Generator,
) -> int:
    active_owners = tuple(owner for owner, nodes in queues.items() if nodes)
    if not active_owners:
        raise D3WorkloadProtocolError(
            "INVALID_PROTOCOL: owner generator exhausted before 64 unique nodes"
        )
    return active_owners[int(rng.integers(len(active_owners)))]


def _uniform_owner_targets(
    *,
    eligible: np.ndarray,
    assignment: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    queues = _owner_node_queues(eligible=eligible, assignment=assignment, rng=rng)
    selected: list[int] = []
    while len(selected) < D3_DELETIONS_PER_STREAM:
        owner = _uniform_nonempty_owner(queues=queues, rng=rng)
        selected.append(queues[owner].pop())
    return tuple(selected)


def _repeated_owner_targets(
    *,
    eligible: np.ndarray,
    assignment: np.ndarray,
    rng: np.random.Generator,
    p_repeat: float = 0.5,
) -> tuple[int, ...]:
    queues = _owner_node_queues(eligible=eligible, assignment=assignment, rng=rng)
    selected: list[int] = []
    selected_owners: list[int] = []
    while len(selected) < D3_DELETIONS_PER_STREAM:
        owner: int | None = None
        recent_owners = selected_owners[-4:]
        if recent_owners and float(rng.random()) < p_repeat:
            candidate = recent_owners[int(rng.integers(len(recent_owners)))]
            if queues[candidate]:
                owner = candidate
        if owner is None:
            owner = _uniform_nonempty_owner(queues=queues, rng=rng)
        selected.append(queues[owner].pop())
        selected_owners.append(owner)
    return tuple(selected)


def _community_localized_targets(
    *,
    eligible: np.ndarray,
    train_mask: np.ndarray,
    topology: CanonicalTopology,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    selected: list[int] = []
    seen: set[int] = set()
    segment_size = 8
    for raw_anchor in rng.permutation(eligible):
        anchor = int(raw_anchor)
        if anchor in seen:
            continue
        distance_one = {
            node
            for node in topology.adjacency[anchor]
            if bool(train_mask[node]) and node != anchor
        }
        distance_two: set[int] = set()
        for node in distance_one:
            for neighbor in topology.adjacency[node]:
                if (
                    bool(train_mask[neighbor])
                    and neighbor != anchor
                    and neighbor not in distance_one
                ):
                    distance_two.add(neighbor)
        local_order = (anchor, *sorted(distance_one), *sorted(distance_two))
        segment = [node for node in local_order if node not in seen][:segment_size]
        if len(segment) < segment_size:
            continue
        selected.extend(segment)
        seen.update(segment)
        if len(selected) == D3_DELETIONS_PER_STREAM:
            return tuple(selected)
    raise D3WorkloadProtocolError(
        "INVALID_PROTOCOL: community generator produced fewer than eight 2-hop segments"
    )


def _concentrated_targets(
    *,
    eligible: np.ndarray,
    assignment: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    for raw_shard in rng.permutation(D3_SHARD_COUNT):
        shard = int(raw_shard)
        nodes = eligible[assignment[eligible] == shard]
        if len(nodes) >= D3_DELETIONS_PER_STREAM:
            queue = rng.permutation(nodes)
            return tuple(int(node) for node in queue[:D3_DELETIONS_PER_STREAM])
    raise D3WorkloadProtocolError(
        "INVALID_PROTOCOL: no shard has 64 active train nodes; no fallback"
    )


def _expected_routes(owner_shards: tuple[int, ...]) -> tuple[str, ...]:
    result: list[str] = []
    for offset in range(0, len(owner_shards), D3_REQUEST_BATCH_SIZE):
        seen: set[int] = set()
        for owner in owner_shards[offset : offset + D3_REQUEST_BATCH_SIZE]:
            if owner in seen:
                result.append("DIRECT_FRESH")
            else:
                seen.add(owner)
                result.append("ELIGIBLE_CANDIDATE")
    return tuple(result)


def generate_d3_deletion_stream(
    *,
    stage: str,
    dataset: str,
    workload: str,
    stream_seed: int,
    train_mask: object,
    shard_assignment: object,
    edge_index: object | None = None,
    topology: CanonicalTopology | None = None,
    deletions: int = D3_DELETIONS_PER_STREAM,
) -> D3DeletionSchedule:
    """Generate one complete frozen D3 stream without accepting model state."""

    _validate_stage_dataset_workload(stage, dataset, workload)
    if (edge_index is None) == (topology is None):
        raise D3WorkloadProtocolError("supply exactly one of edge_index or canonical topology")
    mask_array = np.asarray(train_mask)
    if topology is None:
        if mask_array.ndim != 1:
            raise D3WorkloadProtocolError("train_mask must be one-dimensional")
        topology = canonicalize_undirected_topology(edge_index, node_count=len(mask_array))
    elif not isinstance(topology, CanonicalTopology):
        raise D3WorkloadProtocolError("topology must be CanonicalTopology")

    mask, assignment, eligible = _validated_graph_inputs(
        train_mask=mask_array,
        shard_assignment=shard_assignment,
        topology=topology,
        deletions=deletions,
    )
    workload_rng_seed = derive_workload_rng_seed(
        stage=stage, dataset=dataset, workload=workload, stream_seed=stream_seed
    )
    rng = np.random.Generator(np.random.PCG64(workload_rng_seed))

    if workload == "cal-uniform-quartet-v1":
        targets = tuple(int(node) for node in rng.permutation(eligible)[:64])
    elif workload == "cal-two-hop-localized-quartet-v1":
        targets = _two_hop_targets(eligible=eligible, train_mask=mask, topology=topology, rng=rng)
    elif workload == "formal-uniform-owner-quartet-v2":
        targets = _uniform_owner_targets(eligible=eligible, assignment=assignment, rng=rng)
    elif workload == "formal-repeated-owner-quartet-v2":
        targets = _repeated_owner_targets(eligible=eligible, assignment=assignment, rng=rng)
    elif workload == "formal-community-localized-quartet-v2":
        targets = _community_localized_targets(
            eligible=eligible,
            train_mask=mask,
            topology=topology,
            rng=rng,
        )
    elif workload in {
        "cal-mixed-cross-same-shard-quartet-v1",
        "pilot-mixed-cross-same-shard-quartet-v1",
        "formal-mixed-cross-same-shard-quartet-v1",
        "formal-safety-uniform-three-owner-quartet-v1",
    }:
        targets = _three_owner_targets(
            eligible=eligible,
            assignment=assignment,
            topology=topology,
            rng=rng,
            degree_weighted=False,
        )
    elif workload == "formal-safety-degree-three-owner-quartet-v1":
        targets = _three_owner_targets(
            eligible=eligible,
            assignment=assignment,
            topology=topology,
            rng=rng,
            degree_weighted=True,
        )
    elif workload == "cal-concentrated-owner-shard-quartet-v1":
        targets = _concentrated_targets(eligible=eligible, assignment=assignment, rng=rng)
    else:
        targets = _degree_weighted_targets(eligible=eligible, topology=topology, rng=rng)

    if len(targets) != 64 or len(set(targets)) != 64:
        raise D3WorkloadProtocolError("INVALID_PROTOCOL: workload must produce 64 unique targets")
    if any(not bool(mask[node]) for node in targets):
        raise D3WorkloadProtocolError("INVALID_PROTOCOL: workload selected a non-train node")
    owner_shards = tuple(int(assignment[node]) for node in targets)
    routes = _expected_routes(owner_shards)
    batches = tuple(
        tuple(targets[offset : offset + 4])  # type: ignore[arg-type]
        for offset in range(0, len(targets), 4)
    )
    if any(len(batch) != 4 for batch in batches):
        raise D3WorkloadProtocolError("INVALID_PROTOCOL: incomplete four-request batch")

    if stage == "formal_safety":
        for offset in range(0, 64, 4):
            owners = owner_shards[offset : offset + 4]
            if len(set(owners[:3])) != 3 or owners[3] != owners[0]:
                raise D3WorkloadProtocolError(
                    "INVALID_PROTOCOL: formal-safety batch is not A,B,C,A"
                )
            if routes[offset : offset + 4] != (
                "ELIGIBLE_CANDIDATE",
                "ELIGIBLE_CANDIDATE",
                "ELIGIBLE_CANDIDATE",
                "DIRECT_FRESH",
            ):
                raise D3WorkloadProtocolError(
                    "INVALID_PROTOCOL: formal-safety route layout drifted"
                )
        if routes.count("ELIGIBLE_CANDIDATE") != 48:
            raise D3WorkloadProtocolError(
                "INVALID_PROTOCOL: formal-safety stream must have exactly 48 admissions"
            )

    return D3DeletionSchedule(
        stage=stage,
        dataset=dataset,
        workload=workload,
        stream_seed=int(stream_seed),
        workload_rng_seed=workload_rng_seed,
        targets=targets,
        owner_shards=owner_shards,
        batches=batches,
        expected_routes=routes,
        expected_admission_count=routes.count("ELIGIBLE_CANDIDATE"),
        schedule_digest=_sha256(_int64_le_bytes(targets)),
        topology_digest=topology.digest,
    )


def derive_query_rng_seed(
    *,
    stage: str,
    dataset: str,
    workload: str,
    query_delete_ratio: int,
    model_seed: int,
    stream_seed: int,
) -> int:
    """Derive the exact query PCG64 seed for a frozen cell."""

    _validate_stage_dataset_workload(stage, dataset, workload)
    ratio = _require_plain_int(
        query_delete_ratio, label="query_delete_ratio", minimum=1, maximum=10
    )
    if ratio not in D3_STAGE_QUERY_RATIOS[stage]:
        raise D3WorkloadProtocolError(f"query ratio {ratio} is not frozen for {stage}")
    model = _require_plain_int(model_seed, label="model_seed", minimum=0, maximum=(1 << 64) - 1)
    stream = _require_plain_int(stream_seed, label="stream_seed", minimum=0, maximum=(1 << 64) - 1)
    material = f"{D3_QUERY_RNG_DOMAIN}|{stage}|{dataset}|{workload}|{ratio}|{model}|{stream}"
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def generate_d3_query_schedule(
    *,
    stage: str,
    dataset: str,
    workload: str,
    query_delete_ratio: int,
    model_seed: int,
    stream_seed: int,
    retained_test_nodes: object,
    deletions: int = D3_DELETIONS_PER_STREAM,
    query_batch_size: int = D3_QUERY_BATCH_SIZE,
) -> D3QuerySchedule:
    """Draw one ordered replacement-across-batches query schedule."""

    if (
        isinstance(deletions, bool)
        or not isinstance(deletions, (int, np.integer))
        or int(deletions) != 64
    ):
        raise D3WorkloadProtocolError("D3 query schedule must cover exactly 64 deletions")
    if (
        isinstance(query_batch_size, bool)
        or not isinstance(query_batch_size, (int, np.integer))
        or int(query_batch_size) != 32
    ):
        raise D3WorkloadProtocolError("D3 query batch size must remain exactly 32")
    population_raw = np.asarray(retained_test_nodes)
    if population_raw.ndim != 1 or population_raw.dtype.kind not in {"i", "u"}:
        raise D3WorkloadProtocolError(
            "retained_test_nodes must be a one-dimensional integer vector"
        )
    if (
        population_raw.dtype.kind == "u"
        and population_raw.size
        and int(population_raw.max()) > np.iinfo(np.int64).max
    ):
        raise D3WorkloadProtocolError("retained test node cannot be represented as signed int64")
    population = np.asarray(population_raw, dtype=np.int64)
    if population.size and int(population.min()) < 0:
        raise D3WorkloadProtocolError("retained test node ids must be non-negative")
    if len(population) < 32 or len(np.unique(population)) != len(population):
        raise D3WorkloadProtocolError("retained test population must contain >=32 unique nodes")
    population = np.sort(population)

    seed = derive_query_rng_seed(
        stage=stage,
        dataset=dataset,
        workload=workload,
        query_delete_ratio=query_delete_ratio,
        model_seed=model_seed,
        stream_seed=stream_seed,
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    steps: list[tuple[tuple[int, ...], ...]] = []
    hashes: list[tuple[str, ...]] = []
    for _ in range(64):
        step_batches: list[tuple[int, ...]] = []
        step_hashes: list[str] = []
        for _ in range(int(query_delete_ratio)):
            # Preserve Generator.choice return order exactly; do not sort.
            selected = np.asarray(rng.choice(population, 32, replace=False), dtype=np.int64)
            step_batches.append(tuple(int(node) for node in selected))
            step_hashes.append(canonical_query_node_vector_hash(selected))
        steps.append(tuple(step_batches))
        hashes.append(tuple(step_hashes))
    return D3QuerySchedule(
        stage=stage,
        dataset=dataset,
        workload=workload,
        query_delete_ratio=int(query_delete_ratio),
        model_seed=int(model_seed),
        stream_seed=int(stream_seed),
        query_rng_seed=seed,
        steps=tuple(steps),
        batch_hashes=tuple(hashes),
    )


__all__ = [
    "CANONICAL_TOPOLOGY_DIGEST_IDENTITY",
    "CANONICAL_TOPOLOGY_IDENTITY",
    "D3_DATASETS",
    "D3_DELETIONS_PER_STREAM",
    "D3DeletionSchedule",
    "D3_FORMAL_SAFETY_STREAM_DOMAIN",
    "D3_PARENT_D2_CANONICAL_MANIFEST_HASH",
    "D3QuerySchedule",
    "D3_QUERY_BATCH_SIZE",
    "D3_REQUEST_BATCH_SIZE",
    "D3_SHARD_COUNT",
    "D3_STAGE_QUERY_RATIOS",
    "D3_STAGE_WORKLOADS",
    "D3_STAGE_WORKLOAD_SEEDS",
    "D3WorkloadProtocolError",
    "FORMAL_SAFETY_STREAM_VECTOR_SHA256",
    "FORMAL_SAFETY_STREAM_VECTORS_COMBINED_SHA256",
    "QUERY_BATCH_DIGEST_IDENTITY",
    "CanonicalTopology",
    "assert_formal_safety_seed_known_vectors",
    "canonicalize_undirected_topology",
    "canonical_query_node_vector_hash",
    "derive_formal_safety_stream_seed",
    "derive_query_rng_seed",
    "derive_workload_rng_seed",
    "formal_safety_stream_seed_vector",
    "formal_safety_stream_seed_vector_sha256",
    "formal_safety_stream_vectors_combined_sha256",
    "generate_d3_deletion_stream",
    "generate_d3_query_schedule",
]
