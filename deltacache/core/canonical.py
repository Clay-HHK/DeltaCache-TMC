"""Canonical scientific bytes for the frozen DeltaCache D3 generation.

The functions in this module intentionally avoid ``torch.save`` and pickle.
They accept only finite CPU ``float32`` tensors and use explicit framing so
that the implementation and the independent protocol validator can compare
content hashes without depending on Python object serialization.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from deltacache.state.outputs import PredictionOutput

DELTA_MAGIC = b"DCD3DELTA1\0"
EXACT_XOR_DELTA_MAGIC = b"DCD3XOR1\0"
MODEL_MAGIC = b"DCD3MODEL1\0"
BASE_MODELS_MAGIC = b"DCD3BASE1\0"
QUERY_NODES_MAGIC = b"D3QNODES1\0"
QUERY_OUTPUT_MAGIC = b"D3QOUTPUT1\0"
DELTA_SCHEMA = "deltacache-d3-parameter-delta/v1"
EXACT_XOR_DELTA_SCHEMA = "deltacache-d3-exact-xor-parameter-delta/v1"
LEGACY_ADDITIVE_ENCODING = "float32-additive/v1"
EXACT_XOR_ENCODING = "ieee754-float32-xor-le/v1"
BASE_MODELS_SCHEMA = "deltacache-d3-base-models/v1"
STATE_ROOT_SCHEMA = "d3-represented-state-root/v1"
HISTORY_DOMAIN = "grapheraser-shard-history-v1"
EMPTY_HISTORY_DIGEST = hashlib.sha256(f"{HISTORY_DOMAIN}|empty".encode()).hexdigest()

_UINT64_BE = struct.Struct(">Q")
_HEX_DIGITS = frozenset("0123456789abcdef")


class D3CanonicalError(ValueError):
    """Raised when scientific bytes are malformed or non-canonical."""


class D3NonFiniteCompositionError(D3CanonicalError):
    """A schema-valid XOR mask produced non-finite bits on a stale base."""


def canonical_json_bytes(value: object) -> bytes:
    """Return the frozen compact JSON representation with no trailing bytes."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise D3CanonicalError("value is not canonical-JSON serializable") from error


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def require_lower_hex(value: str, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HEX_DIGITS for character in value)
    ):
        raise D3CanonicalError(f"{field_name} must be canonical lowercase SHA256 hex")
    return value


def _canonical_decimal(value: int, field_name: str) -> str:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise D3CanonicalError(f"{field_name} must be a non-negative integer")
    return str(value)


def history_digest(prior_digest: str, sequence: int, target_node: int) -> str:
    """Advance the frozen owner-local history digest."""

    require_lower_hex(prior_digest, "prior_digest")
    if sequence <= 0:
        raise D3CanonicalError("history sequence must be one-based and positive")
    payload = (
        f"{HISTORY_DOMAIN}|{prior_digest}|"
        f"{_canonical_decimal(sequence, 'sequence')}|"
        f"{_canonical_decimal(target_node, 'target_node')}"
    ).encode()
    return sha256_hex(payload)


def _validated_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[tuple[str, torch.Tensor], ...]:
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise D3CanonicalError("state_dict must be a non-empty tensor mapping")
    names = tuple(state_dict)
    if any(not isinstance(name, str) or not name for name in names):
        raise D3CanonicalError("tensor names must be non-empty strings")
    if len(set(names)) != len(names):
        raise D3CanonicalError("tensor names must be unique")
    result: list[tuple[str, torch.Tensor]] = []
    for name in sorted(names):
        tensor = state_dict[name]
        if not isinstance(tensor, torch.Tensor):
            raise D3CanonicalError(f"tensor {name!r} is not a torch.Tensor")
        if tensor.device.type != "cpu":
            raise D3CanonicalError(f"tensor {name!r} must already be on CPU")
        if tensor.dtype is not torch.float32:
            raise D3CanonicalError(f"tensor {name!r} must be torch.float32")
        if tensor.requires_grad:
            tensor = tensor.detach()
        if not tensor.is_contiguous():
            raise D3CanonicalError(f"tensor {name!r} must already be contiguous")
        if not torch.isfinite(tensor).all():
            raise D3CanonicalError(f"tensor {name!r} must contain only finite values")
        result.append((name, tensor.detach()))
    return tuple(result)


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    array = tensor.detach().numpy()
    if array.dtype != np.dtype(np.float32):
        raise D3CanonicalError("tensor NumPy view must retain float32 dtype")
    little = np.ascontiguousarray(array.astype(np.dtype("<f4"), copy=False))
    return little.tobytes(order="C")


def tensor_layout_records(
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[dict[str, object], ...]:
    return tuple(
        {"dtype": "float32-le", "name": name, "shape": list(tensor.shape)}
        for name, tensor in _validated_state_dict(state_dict)
    )


def tensor_layout_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    return sha256_hex(canonical_json_bytes(tensor_layout_records(state_dict)))


def model_fingerprint_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> str:
    items = _validated_state_dict(state_dict)
    header = canonical_json_bytes(
        tuple(
            {"dtype": "float32-le", "name": name, "shape": list(tensor.shape)}
            for name, tensor in items
        )
    )
    digest = hashlib.sha256()
    digest.update(MODEL_MAGIC)
    digest.update(_UINT64_BE.pack(len(header)))
    digest.update(header)
    for _, tensor in items:
        digest.update(_tensor_bytes(tensor))
    return digest.hexdigest()


def model_fingerprint(model: torch.nn.Module) -> str:
    return model_fingerprint_from_state_dict(model.state_dict())


@dataclass(frozen=True)
class D3DeltaHeader:
    backend: str
    backend_version: str
    config_digest: str
    partition_digest: str
    owner_shard: int
    owner_version: int
    owner_history_digest: str
    base_model_fingerprint: str
    layout_digest: str
    target_node: int
    affected_digest: str
    build_step: int

    def __post_init__(self) -> None:
        if not self.backend or not self.backend_version:
            raise D3CanonicalError("backend identity must be non-empty")
        for field_name in (
            "config_digest",
            "partition_digest",
            "owner_history_digest",
            "base_model_fingerprint",
            "layout_digest",
            "affected_digest",
        ):
            require_lower_hex(getattr(self, field_name), field_name)
        for field_name in ("owner_shard", "owner_version", "target_node", "build_step"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise D3CanonicalError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class D3ParameterDelta:
    """Opaque authenticated parameter transition; never a replacement state dict."""

    payload: bytes
    payload_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes):
            raise TypeError("delta payload must be immutable bytes")
        require_lower_hex(self.payload_sha256, "payload_sha256")
        if sha256_hex(self.payload) != self.payload_sha256:
            raise D3CanonicalError("delta payload SHA256 mismatch")

    @property
    def byte_length(self) -> int:
        return len(self.payload)


@dataclass(frozen=True)
class DecodedParameterDelta:
    header: D3DeltaHeader
    encoding: str
    tensors: Mapping[str, torch.Tensor | np.ndarray]


_DELTA_HEADER_KEYS = frozenset(
    {
        "affected_digest",
        "backend",
        "backend_version",
        "base_model_fingerprint",
        "build_step",
        "config_digest",
        "layout_digest",
        "owner_history_digest",
        "owner_shard",
        "owner_version",
        "partition_digest",
        "schema",
        "target_node",
        "tensors",
    }
)
_EXACT_XOR_DELTA_HEADER_KEYS = _DELTA_HEADER_KEYS | {"encoding"}
_TENSOR_RECORD_KEYS = frozenset({"name", "nbytes", "offset", "shape"})


def _layout_digest_from_tensor_records(records: Sequence[Mapping[str, object]]) -> str:
    layout = tuple(
        {
            "dtype": "float32-le",
            "name": record["name"],
            "shape": record["shape"],
        }
        for record in records
    )
    return sha256_hex(canonical_json_bytes(layout))


def encode_parameter_delta(
    tensors: Mapping[str, torch.Tensor],
    header: D3DeltaHeader,
) -> D3ParameterDelta:
    items = _validated_state_dict(tensors)
    records: list[dict[str, object]] = []
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in items:
        chunk = _tensor_bytes(tensor)
        records.append(
            {
                "name": name,
                "nbytes": len(chunk),
                "offset": offset,
                "shape": list(tensor.shape),
            }
        )
        chunks.append(chunk)
        offset += len(chunk)
    header_object = {
        "affected_digest": header.affected_digest,
        "backend": header.backend,
        "backend_version": header.backend_version,
        "base_model_fingerprint": header.base_model_fingerprint,
        "build_step": header.build_step,
        "config_digest": header.config_digest,
        "layout_digest": header.layout_digest,
        "owner_history_digest": header.owner_history_digest,
        "owner_shard": header.owner_shard,
        "owner_version": header.owner_version,
        "partition_digest": header.partition_digest,
        "schema": DELTA_SCHEMA,
        "target_node": header.target_node,
        "tensors": records,
    }
    header_bytes = canonical_json_bytes(header_object)
    payload = DELTA_MAGIC + _UINT64_BE.pack(len(header_bytes)) + header_bytes + b"".join(chunks)
    return D3ParameterDelta(payload=payload, payload_sha256=sha256_hex(payload))


def decode_parameter_delta(delta: D3ParameterDelta) -> DecodedParameterDelta:
    if not isinstance(delta, D3ParameterDelta):
        raise TypeError("delta must be a D3ParameterDelta")
    payload = delta.payload
    if payload.startswith(DELTA_MAGIC):
        magic = DELTA_MAGIC
        expected_schema = DELTA_SCHEMA
        expected_keys = _DELTA_HEADER_KEYS
        encoding = LEGACY_ADDITIVE_ENCODING
    elif payload.startswith(EXACT_XOR_DELTA_MAGIC):
        magic = EXACT_XOR_DELTA_MAGIC
        expected_schema = EXACT_XOR_DELTA_SCHEMA
        expected_keys = _EXACT_XOR_DELTA_HEADER_KEYS
        encoding = EXACT_XOR_ENCODING
    else:
        raise D3CanonicalError("delta payload magic is invalid")
    prefix_length = len(magic) + _UINT64_BE.size
    if len(payload) < prefix_length:
        raise D3CanonicalError("delta payload prefix is truncated")
    header_length = _UINT64_BE.unpack_from(payload, len(magic))[0]
    header_start = prefix_length
    header_end = header_start + header_length
    if header_end > len(payload):
        raise D3CanonicalError("delta header is truncated")
    header_bytes = payload[header_start:header_end]
    try:
        header_object = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise D3CanonicalError("delta header is not valid UTF-8 JSON") from error
    if canonical_json_bytes(header_object) != header_bytes:
        raise D3CanonicalError("delta header JSON is not canonical")
    if not isinstance(header_object, dict) or frozenset(header_object) != expected_keys:
        raise D3CanonicalError("delta header keys do not match the frozen schema")
    if header_object["schema"] != expected_schema:
        raise D3CanonicalError("delta schema identity is unsupported")
    if encoding == EXACT_XOR_ENCODING and header_object["encoding"] != EXACT_XOR_ENCODING:
        raise D3CanonicalError("exact XOR delta encoding identity is unsupported")
    records = header_object["tensors"]
    if not isinstance(records, list) or not records:
        raise D3CanonicalError("delta tensor table must be a non-empty list")
    tensor_bytes = payload[header_end:]
    names: list[str] = []
    tensors: dict[str, torch.Tensor | np.ndarray] = {}
    expected_offset = 0
    for record in records:
        if not isinstance(record, dict) or frozenset(record) != _TENSOR_RECORD_KEYS:
            raise D3CanonicalError("delta tensor record keys are invalid")
        name = record["name"]
        shape = record["shape"]
        offset = record["offset"]
        nbytes = record["nbytes"]
        if not isinstance(name, str) or not name:
            raise D3CanonicalError("delta tensor name must be non-empty")
        if not isinstance(shape, list) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in shape
        ):
            raise D3CanonicalError("delta tensor shape is invalid")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or isinstance(nbytes, bool)
            or not isinstance(nbytes, int)
            or offset != expected_offset
        ):
            raise D3CanonicalError("delta tensor offsets are not canonical")
        element_count = math.prod(shape)
        if nbytes != element_count * 4 or offset + nbytes > len(tensor_bytes):
            raise D3CanonicalError("delta tensor byte length is invalid")
        raw = tensor_bytes[offset : offset + nbytes]
        if encoding == LEGACY_ADDITIVE_ENCODING:
            array = np.frombuffer(raw, dtype=np.dtype("<f4")).reshape(tuple(shape)).copy()
            if not np.isfinite(array).all():
                raise D3CanonicalError("delta tensor contains non-finite values")
            tensors[name] = torch.from_numpy(array).contiguous()
        else:
            # XOR masks are arbitrary IEEE-754 bit patterns, so interpreting
            # them as float32 here would incorrectly reject masks whose bits
            # happen to encode a NaN.  Keep the canonical little-endian words.
            tensors[name] = (
                np.frombuffer(raw, dtype=np.dtype("<u4")).reshape(tuple(shape)).copy()
            )
        names.append(name)
        expected_offset += nbytes
    if names != sorted(names) or len(set(names)) != len(names):
        raise D3CanonicalError("delta tensors must have unique sorted names")
    if expected_offset != len(tensor_bytes):
        raise D3CanonicalError("delta payload has trailing tensor bytes")
    header = D3DeltaHeader(
        backend=header_object["backend"],
        backend_version=header_object["backend_version"],
        config_digest=header_object["config_digest"],
        partition_digest=header_object["partition_digest"],
        owner_shard=header_object["owner_shard"],
        owner_version=header_object["owner_version"],
        owner_history_digest=header_object["owner_history_digest"],
        base_model_fingerprint=header_object["base_model_fingerprint"],
        layout_digest=header_object["layout_digest"],
        target_node=header_object["target_node"],
        affected_digest=header_object["affected_digest"],
        build_step=header_object["build_step"],
    )
    actual_layout = _layout_digest_from_tensor_records(records)
    if actual_layout != header.layout_digest:
        raise D3CanonicalError("delta tensor layout digest mismatch")
    return DecodedParameterDelta(header=header, encoding=encoding, tensors=tensors)


def parameter_delta_from_models(
    base_model: torch.nn.Module,
    successor_model: torch.nn.Module,
    header: D3DeltaHeader,
    *,
    encoding: str = EXACT_XOR_ENCODING,
) -> D3ParameterDelta:
    base_items = _validated_state_dict(base_model.state_dict())
    successor_items = _validated_state_dict(successor_model.state_dict())
    if tuple(name for name, _ in base_items) != tuple(name for name, _ in successor_items):
        raise D3CanonicalError("base and successor tensor names differ")
    for (name, base), (_, successor) in zip(base_items, successor_items, strict=True):
        if base.shape != successor.shape:
            raise D3CanonicalError(f"tensor shape differs for {name!r}")
    if model_fingerprint(base_model) != header.base_model_fingerprint:
        raise D3CanonicalError("delta header base-model fingerprint is stale")
    if tensor_layout_digest(base_model.state_dict()) != header.layout_digest:
        raise D3CanonicalError("delta header layout digest is stale")
    if tensor_layout_digest(successor_model.state_dict()) != header.layout_digest:
        raise D3CanonicalError("successor model layout differs from the delta header")
    if encoding == LEGACY_ADDITIVE_ENCODING:
        deltas = {
            name: (successor - base).detach().cpu().contiguous()
            for (name, base), (_, successor) in zip(
                base_items, successor_items, strict=True
            )
        }
        return encode_parameter_delta(deltas, header)
    if encoding != EXACT_XOR_ENCODING:
        raise D3CanonicalError("parameter delta encoding is unsupported")

    records: list[dict[str, object]] = []
    chunks: list[bytes] = []
    offset = 0
    for (name, base), (_, successor) in zip(base_items, successor_items, strict=True):
        base_words = np.frombuffer(_tensor_bytes(base), dtype=np.dtype("<u4"))
        successor_words = np.frombuffer(_tensor_bytes(successor), dtype=np.dtype("<u4"))
        chunk = np.bitwise_xor(base_words, successor_words).astype(
            np.dtype("<u4"), copy=False
        ).tobytes(order="C")
        records.append(
            {
                "name": name,
                "nbytes": len(chunk),
                "offset": offset,
                "shape": list(base.shape),
            }
        )
        chunks.append(chunk)
        offset += len(chunk)
    header_object = {
        "affected_digest": header.affected_digest,
        "backend": header.backend,
        "backend_version": header.backend_version,
        "base_model_fingerprint": header.base_model_fingerprint,
        "build_step": header.build_step,
        "config_digest": header.config_digest,
        "encoding": EXACT_XOR_ENCODING,
        "layout_digest": header.layout_digest,
        "owner_history_digest": header.owner_history_digest,
        "owner_shard": header.owner_shard,
        "owner_version": header.owner_version,
        "partition_digest": header.partition_digest,
        "schema": EXACT_XOR_DELTA_SCHEMA,
        "target_node": header.target_node,
        "tensors": records,
    }
    header_bytes = canonical_json_bytes(header_object)
    payload = (
        EXACT_XOR_DELTA_MAGIC
        + _UINT64_BE.pack(len(header_bytes))
        + header_bytes
        + b"".join(chunks)
    )
    return D3ParameterDelta(payload=payload, payload_sha256=sha256_hex(payload))


def compose_parameter_delta(
    base_model: torch.nn.Module,
    delta: D3ParameterDelta,
    *,
    require_base_fingerprint: bool = True,
) -> torch.nn.Module:
    decoded = decode_parameter_delta(delta)
    if tensor_layout_digest(base_model.state_dict()) != decoded.header.layout_digest:
        raise D3CanonicalError("delta tensor layout does not match the base model")
    if (
        require_base_fingerprint
        and model_fingerprint(base_model) != decoded.header.base_model_fingerprint
    ):
        raise D3CanonicalError("delta base-model fingerprint does not match")
    result = copy.deepcopy(base_model).cpu()
    result_state = result.state_dict()
    if tuple(sorted(result_state)) != tuple(decoded.tensors):
        raise D3CanonicalError("delta tensor set does not match the base model")
    with torch.no_grad():
        for name in sorted(result_state):
            destination = result_state[name]
            if destination.dtype is not torch.float32 or destination.device.type != "cpu":
                raise D3CanonicalError("base model tensors must be CPU float32")
            encoded = decoded.tensors[name]
            if decoded.encoding == LEGACY_ADDITIVE_ENCODING:
                if not isinstance(encoded, torch.Tensor):
                    raise D3CanonicalError("legacy additive tensor has invalid decoded type")
                destination.add_(encoded)
                continue
            if decoded.encoding != EXACT_XOR_ENCODING or not isinstance(encoded, np.ndarray):
                raise D3CanonicalError("exact XOR tensor has invalid decoded type")
            base_words = np.frombuffer(_tensor_bytes(destination), dtype=np.dtype("<u4"))
            mask_words = encoded.reshape(-1)
            if base_words.shape != mask_words.shape:
                raise D3CanonicalError("exact XOR tensor shape does not match the base model")
            successor_words = np.bitwise_xor(base_words, mask_words).astype(
                np.dtype("<u4"), copy=False
            )
            successor = successor_words.view(np.dtype("<f4")).reshape(destination.shape).copy()
            if not np.isfinite(successor).all():
                raise D3NonFiniteCompositionError(
                    "exact XOR composition produced a non-finite model"
                )
            destination.copy_(torch.from_numpy(successor))
    return result


def partition_digest(shard_assignment: torch.Tensor) -> str:
    if not isinstance(shard_assignment, torch.Tensor) or shard_assignment.ndim != 1:
        raise D3CanonicalError("shard_assignment must be a one-dimensional tensor")
    if shard_assignment.dtype is not torch.int64 or shard_assignment.device.type != "cpu":
        raise D3CanonicalError("shard_assignment must be CPU int64")
    array = shard_assignment.detach().contiguous().numpy().astype(np.dtype("<i8"), copy=False)
    return sha256_hex(_UINT64_BE.pack(len(array)) + array.tobytes(order="C"))


def immutable_float32_payload_digest(payload: torch.Tensor) -> str:
    """Hash a canonical backend-owned immutable float32 vector."""

    if not isinstance(payload, torch.Tensor) or payload.ndim != 1:
        raise D3CanonicalError("immutable backend payload must be a one-dimensional tensor")
    if payload.dtype is not torch.float32 or payload.device.type != "cpu":
        raise D3CanonicalError("immutable backend payload must be CPU float32")
    if not payload.is_contiguous() or not torch.isfinite(payload).all():
        raise D3CanonicalError("immutable backend payload must be finite and contiguous")
    array = payload.detach().numpy().astype(np.dtype("<f4"), copy=False)
    return sha256_hex(_UINT64_BE.pack(len(array)) + array.tobytes(order="C"))


def parent_structure_digest(
    shard_assignment: torch.Tensor,
    immutable_payload: torch.Tensor | None = None,
) -> str:
    """Bind a parent assignment and optional backend-supplied immutable state.

    With no payload this returns the historical assignment digest byte-for-byte,
    preserving checkpoint/plain/GIF identities.  GraphRevoker supplies its
    frozen optimal weights, so candidate headers bind both method components.
    """

    assignment_digest = partition_digest(shard_assignment)
    if immutable_payload is None:
        return assignment_digest
    payload_digest = immutable_float32_payload_digest(immutable_payload)
    material = canonical_json_bytes(
        {
            "assignment_digest": assignment_digest,
            "immutable_payload_digest": payload_digest,
            "schema": "d3-parent-structure/v1",
        }
    )
    return sha256_hex(material)


def canonical_affected_nodes(
    edge_index: torch.Tensor,
    *,
    target_node: int,
    allowed_nodes: torch.Tensor | None = None,
) -> tuple[int, ...]:
    """Return the sorted undirected distance<=2 closure before target deletion."""

    if not isinstance(edge_index, torch.Tensor) or edge_index.shape[0] != 2:
        raise D3CanonicalError("edge_index must have shape (2,E)")
    if edge_index.dtype is not torch.int64:
        raise D3CanonicalError("edge_index must be int64")
    if target_node < 0:
        raise D3CanonicalError("target_node must be non-negative")
    edges = edge_index.detach().cpu().contiguous().numpy().T
    allowed: set[int] | None = None
    if allowed_nodes is not None:
        if allowed_nodes.dtype is torch.bool:
            allowed = set(
                int(value)
                for value in allowed_nodes.detach().cpu().nonzero(as_tuple=True)[0].tolist()
            )
        elif allowed_nodes.dtype is torch.int64:
            allowed = set(int(value) for value in allowed_nodes.detach().cpu().tolist())
        else:
            raise D3CanonicalError("allowed_nodes must be bool mask or int64 vector")
        if target_node not in allowed:
            raise D3CanonicalError("target_node is outside the allowed owner graph")
    adjacency: dict[int, set[int]] = {}
    canonical_edges: set[tuple[int, int]] = set()
    for raw_source, raw_target in edges:
        source = int(raw_source)
        target = int(raw_target)
        if source == target:
            continue
        if allowed is not None and (source not in allowed or target not in allowed):
            continue
        canonical_edges.add((min(source, target), max(source, target)))
    for source, target in sorted(canonical_edges):
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    visited = {target_node}
    frontier = {target_node}
    for _ in range(2):
        following: set[int] = set()
        for node in sorted(frontier):
            following.update(adjacency.get(node, ()))
        following.difference_update(visited)
        visited.update(following)
        frontier = following
    return tuple(sorted(visited))


def affected_digest(nodes: Sequence[int]) -> str:
    canonical = tuple(int(node) for node in nodes)
    if canonical != tuple(sorted(set(canonical))) or any(node < 0 for node in canonical):
        raise D3CanonicalError("affected nodes must be sorted unique non-negative ids")
    array = np.asarray(canonical, dtype=np.dtype("<i8"))
    return sha256_hex(_UINT64_BE.pack(len(canonical)) + array.tobytes(order="C"))


def selected_node_bytes(node_ids: np.ndarray | torch.Tensor) -> bytes:
    if isinstance(node_ids, torch.Tensor):
        if node_ids.device.type != "cpu" or node_ids.dtype is not torch.int64:
            raise D3CanonicalError("selected nodes must be CPU int64")
        array = node_ids.detach().contiguous().numpy()
    else:
        array = np.asarray(node_ids)
        if array.dtype != np.dtype(np.int64):
            raise D3CanonicalError("selected nodes must already be NumPy int64")
    if array.ndim != 1:
        raise D3CanonicalError("selected nodes must be one-dimensional")
    little = np.ascontiguousarray(array.astype(np.dtype("<i8"), copy=False))
    return QUERY_NODES_MAGIC + _UINT64_BE.pack(len(array)) + little.tobytes(order="C")


def selected_node_sha256(node_ids: np.ndarray | torch.Tensor) -> str:
    return sha256_hex(selected_node_bytes(node_ids))


def probability_output_bytes(
    probabilities: np.ndarray | torch.Tensor,
    *,
    expected_rows: int | None = None,
) -> bytes:
    if isinstance(probabilities, torch.Tensor):
        if probabilities.device.type != "cpu" or probabilities.dtype is not torch.float32:
            raise D3CanonicalError("probabilities must already be CPU torch.float32")
        array = probabilities.detach().contiguous().numpy()
    else:
        array = np.asarray(probabilities)
        if array.dtype != np.dtype(np.float32):
            raise D3CanonicalError("probabilities must already be NumPy float32")
    if array.ndim != 2:
        raise D3CanonicalError("probabilities must have shape (rows,classes)")
    rows, classes = array.shape
    if expected_rows is not None and rows != expected_rows:
        raise D3CanonicalError(f"probability rows {rows} != expected {expected_rows}")
    if classes <= 0 or not np.isfinite(array).all():
        raise D3CanonicalError("probabilities must be finite with at least one class")
    little = np.ascontiguousarray(array.astype(np.dtype("<f4"), copy=False))
    return (
        QUERY_OUTPUT_MAGIC
        + _UINT64_BE.pack(rows)
        + _UINT64_BE.pack(classes)
        + little.tobytes(order="C")
    )


def probability_output_sha256(
    probabilities: np.ndarray | torch.Tensor,
    *,
    expected_rows: int | None = None,
) -> str:
    return sha256_hex(probability_output_bytes(probabilities, expected_rows=expected_rows))


@dataclass(frozen=True)
class D3OutputComparison:
    max_probability_error: float
    class_disagreement_count: int
    class_disagreement_rate: float
    retained_accuracy_gap: float


def validate_prediction_output(
    output: PredictionOutput,
    *,
    expected_mask: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> float:
    probabilities = np.asarray(output.probabilities)
    parameters = np.asarray(output.parameters)
    mask = np.asarray(output.eval_mask)
    if probabilities.dtype != np.dtype(np.float32):
        raise D3CanonicalError("prediction probabilities must already be float32")
    if probabilities.ndim != 2 or mask.dtype != np.dtype(bool) or mask.ndim != 1:
        raise D3CanonicalError("prediction shape or mask dtype is invalid")
    if len(mask) != len(probabilities) or not np.isfinite(probabilities).all():
        raise D3CanonicalError("prediction rows or numeric values are invalid")
    if not np.isfinite(parameters).all() or np.any(probabilities < 0):
        raise D3CanonicalError("prediction parameters/probabilities are invalid")
    row_sums = probabilities.sum(axis=1, dtype=np.float64)
    if np.any(row_sums <= 0) or np.any(np.abs(row_sums - 1.0) > 1e-5):
        raise D3CanonicalError("prediction probabilities are not a simplex")
    if expected_mask is not None:
        expected = np.asarray(expected_mask)
        if expected.dtype != np.dtype(bool) or not np.array_equal(mask, expected):
            raise D3CanonicalError("prediction eval mask differs from the frozen mask")
    if not mask.any():
        raise D3CanonicalError("prediction eval mask is empty")
    if not math.isfinite(output.accuracy) or not 0.0 <= output.accuracy <= 1.0:
        raise D3CanonicalError("stored accuracy must be finite in [0,1]")
    if labels is None:
        return float(output.accuracy)
    label_array = np.asarray(labels)
    if label_array.ndim != 1 or len(label_array) != len(mask):
        raise D3CanonicalError("authenticated labels do not match prediction rows")
    selected = np.flatnonzero(mask)
    predicted = np.argmax(probabilities[selected], axis=1)
    accuracy = float(np.count_nonzero(predicted == label_array[selected]) / len(selected))
    if abs(float(output.accuracy) - accuracy) > 1e-7:
        raise D3CanonicalError("stored accuracy differs from authenticated recomputation")
    return accuracy


def compare_prediction_outputs(
    first: PredictionOutput,
    second: PredictionOutput,
    *,
    expected_mask: np.ndarray,
    labels: np.ndarray,
) -> D3OutputComparison:
    first_accuracy = validate_prediction_output(first, expected_mask=expected_mask, labels=labels)
    second_accuracy = validate_prediction_output(second, expected_mask=expected_mask, labels=labels)
    first_probabilities = np.asarray(first.probabilities)
    second_probabilities = np.asarray(second.probabilities)
    if first_probabilities.shape != second_probabilities.shape:
        raise D3CanonicalError("prediction probability shapes differ")
    if not np.array_equal(np.asarray(first.eval_mask), np.asarray(second.eval_mask)):
        raise D3CanonicalError("prediction masks differ; intersection shrinking is forbidden")
    selected = np.asarray(expected_mask, dtype=bool)
    error = float(np.max(np.abs(first_probabilities[selected] - second_probabilities[selected])))
    first_class = np.argmax(first_probabilities[selected], axis=1)
    second_class = np.argmax(second_probabilities[selected], axis=1)
    disagreement_count = int(np.count_nonzero(first_class != second_class))
    return D3OutputComparison(
        max_probability_error=error,
        class_disagreement_count=disagreement_count,
        class_disagreement_rate=float(disagreement_count / int(selected.sum())),
        retained_accuracy_gap=abs(first_accuracy - second_accuracy),
    )


def deleted_train_mask_digest(mask: np.ndarray | torch.Tensor) -> str:
    if isinstance(mask, torch.Tensor):
        if mask.device.type != "cpu" or mask.dtype is not torch.bool or mask.ndim != 1:
            raise D3CanonicalError("deleted mask must be one-dimensional CPU bool")
        array = mask.detach().contiguous().numpy().astype(np.uint8, copy=False)
    else:
        raw = np.asarray(mask)
        if raw.dtype != np.dtype(bool) or raw.ndim != 1:
            raise D3CanonicalError("deleted mask must be one-dimensional bool")
        array = raw.astype(np.uint8, copy=False)
    packed = np.packbits(array, bitorder="little")
    return sha256_hex(_UINT64_BE.pack(len(array)) + packed.tobytes())


def deletion_order_digest(targets: Sequence[int]) -> str:
    values = tuple(int(target) for target in targets)
    if any(target < 0 for target in values):
        raise D3CanonicalError("deletion targets must be non-negative")
    array = np.asarray(values, dtype=np.dtype("<i8"))
    return sha256_hex(_UINT64_BE.pack(len(values)) + array.tobytes(order="C"))


ROUTE_CODES = {
    "CANDIDATE": 1,
    "FRESH_DIRECT": 2,
    "FRESH_INVALID": 3,
    "FRESH_UNKNOWN": 4,
    "FRESH_ORACLE": 5,
}


def route_history_digest(routes: Sequence[str]) -> str:
    try:
        codes = bytes(ROUTE_CODES[route] for route in routes)
    except KeyError as error:
        raise D3CanonicalError(f"unsupported route {error.args[0]!r}") from error
    return sha256_hex(_UINT64_BE.pack(len(codes)) + codes)


_STATE_ROOT_KEYS = frozenset(
    {
        "backend",
        "backend_version",
        "checkpoint_generation",
        "committed_deletions",
        "config_digest",
        "dataset_sha256",
        "deleted_train_mask_digest",
        "deletion_order_digest",
        "partition_digest",
        "route_history_digest",
        "schema",
        "shards",
        "tensor_layout_digest",
    }
)


def represented_state_root(state_object: Mapping[str, object]) -> str:
    if not isinstance(state_object, Mapping) or frozenset(state_object) != _STATE_ROOT_KEYS:
        raise D3CanonicalError("represented state object keys do not match the frozen schema")
    if state_object["schema"] != STATE_ROOT_SCHEMA:
        raise D3CanonicalError("represented state schema is invalid")
    return sha256_hex(canonical_json_bytes(dict(state_object)))


def encode_base_models(models: Sequence[torch.nn.Module]) -> bytes:
    """Encode a deterministic base-only model collection for checkpoints."""

    if not models:
        raise D3CanonicalError("at least one base model is required")
    records: list[dict[str, object]] = []
    chunks: list[bytes] = []
    offset = 0
    for shard_id, model in enumerate(models):
        items = _validated_state_dict(model.state_dict())
        tensor_records: list[dict[str, object]] = []
        for name, tensor in items:
            chunk = _tensor_bytes(tensor)
            tensor_records.append(
                {
                    "name": name,
                    "nbytes": len(chunk),
                    "offset": offset,
                    "shape": list(tensor.shape),
                }
            )
            chunks.append(chunk)
            offset += len(chunk)
        records.append(
            {
                "model_fingerprint": model_fingerprint(model),
                "shard_id": shard_id,
                "tensors": tensor_records,
            }
        )
    header = canonical_json_bytes(
        {"schema": BASE_MODELS_SCHEMA, "shard_count": len(models), "shards": records}
    )
    return BASE_MODELS_MAGIC + _UINT64_BE.pack(len(header)) + header + b"".join(chunks)


def decode_base_models(
    payload: bytes,
    templates: Sequence[torch.nn.Module],
) -> tuple[torch.nn.Module, ...]:
    if not isinstance(payload, bytes) or not payload.startswith(BASE_MODELS_MAGIC):
        raise D3CanonicalError("base-model payload magic is invalid")
    prefix = len(BASE_MODELS_MAGIC) + _UINT64_BE.size
    if len(payload) < prefix:
        raise D3CanonicalError("base-model payload is truncated")
    header_length = _UINT64_BE.unpack_from(payload, len(BASE_MODELS_MAGIC))[0]
    header_end = prefix + header_length
    if header_end > len(payload):
        raise D3CanonicalError("base-model header is truncated")
    header_bytes = payload[prefix:header_end]
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise D3CanonicalError("base-model header is invalid") from error
    if canonical_json_bytes(header) != header_bytes:
        raise D3CanonicalError("base-model header is not canonical")
    if (
        not isinstance(header, dict)
        or frozenset(header) != {"schema", "shard_count", "shards"}
        or header["schema"] != BASE_MODELS_SCHEMA
        or header["shard_count"] != len(templates)
        or not isinstance(header["shards"], list)
        or len(header["shards"]) != len(templates)
    ):
        raise D3CanonicalError("base-model header schema is invalid")
    raw = payload[header_end:]
    models: list[torch.nn.Module] = []
    consumed = 0
    for shard_id, (record, template) in enumerate(zip(header["shards"], templates, strict=True)):
        if (
            not isinstance(record, dict)
            or frozenset(record) != {"model_fingerprint", "shard_id", "tensors"}
            or record["shard_id"] != shard_id
            or not isinstance(record["tensors"], list)
        ):
            raise D3CanonicalError("base-model shard record is invalid")
        model = copy.deepcopy(template).cpu()
        state = model.state_dict()
        tensor_records = record["tensors"]
        if [item.get("name") for item in tensor_records] != sorted(state):
            raise D3CanonicalError("base-model tensor names do not match template")
        with torch.no_grad():
            for tensor_record in tensor_records:
                if (
                    not isinstance(tensor_record, dict)
                    or frozenset(tensor_record) != _TENSOR_RECORD_KEYS
                ):
                    raise D3CanonicalError("base-model tensor record is invalid")
                name = tensor_record["name"]
                shape = tensor_record["shape"]
                offset = tensor_record["offset"]
                nbytes = tensor_record["nbytes"]
                destination = state[name]
                if (
                    offset != consumed
                    or shape != list(destination.shape)
                    or nbytes != destination.numel() * 4
                    or offset + nbytes > len(raw)
                ):
                    raise D3CanonicalError("base-model tensor framing is invalid")
                array = np.frombuffer(raw[offset : offset + nbytes], dtype=np.dtype("<f4"))
                array = array.reshape(tuple(shape)).copy()
                if not np.isfinite(array).all():
                    raise D3CanonicalError("base-model tensor contains non-finite values")
                destination.copy_(torch.from_numpy(array))
                consumed += nbytes
        if model_fingerprint(model) != record["model_fingerprint"]:
            raise D3CanonicalError("base-model fingerprint mismatch")
        models.append(model)
    if consumed != len(raw):
        raise D3CanonicalError("base-model payload has trailing bytes")
    return tuple(models)


__all__ = [
    "BASE_MODELS_MAGIC",
    "D3CanonicalError",
    "D3DeltaHeader",
    "D3NonFiniteCompositionError",
    "D3OutputComparison",
    "D3ParameterDelta",
    "DecodedParameterDelta",
    "EMPTY_HISTORY_DIGEST",
    "EXACT_XOR_DELTA_MAGIC",
    "EXACT_XOR_DELTA_SCHEMA",
    "EXACT_XOR_ENCODING",
    "HISTORY_DOMAIN",
    "LEGACY_ADDITIVE_ENCODING",
    "affected_digest",
    "canonical_affected_nodes",
    "canonical_json_bytes",
    "compare_prediction_outputs",
    "compose_parameter_delta",
    "decode_base_models",
    "decode_parameter_delta",
    "deleted_train_mask_digest",
    "deletion_order_digest",
    "encode_base_models",
    "encode_parameter_delta",
    "history_digest",
    "model_fingerprint",
    "model_fingerprint_from_state_dict",
    "parameter_delta_from_models",
    "partition_digest",
    "probability_output_bytes",
    "probability_output_sha256",
    "represented_state_root",
    "route_history_digest",
    "selected_node_bytes",
    "selected_node_sha256",
    "sha256_hex",
    "tensor_layout_digest",
    "tensor_layout_records",
    "validate_prediction_output",
]
