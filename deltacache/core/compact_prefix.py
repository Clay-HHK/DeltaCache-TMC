"""Read-set-only transport for the registered cold-prefix training rule."""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields

import torch

from deltacache.state.backends.grapheraser import GraphEraserState
from .adapter import D3ProtocolError
from .cold_prefix import require_cold_plain
from .content_cache import backend_digests


@dataclass(frozen=True)
class CompactColdView:
    state_fields: dict
    data_fields: dict
    static_digests: dict[str, str]
    static_overrides: dict[str, torch.Tensor]
    model_count: int


def same_tensor_bytes(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    import numpy as np
    a = left.detach().cpu().contiguous().numpy().reshape(-1).view(np.uint8)
    b = right.detach().cpu().contiguous().numpy().reshape(-1).view(np.uint8)
    return bool(np.array_equal(a, b))


def pack_cold_view(backend: object, view: GraphEraserState) -> CompactColdView:
    require_cold_plain(backend)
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
        data_fields={name: value for name, value in view.data.to_dict().items()
                     if name not in ('x', 'y')},
        static_digests=static, static_overrides=overrides,
        model_count=len(view.shard_models),
    )


def unpack_cold_view(backend: object, packet: CompactColdView) -> GraphEraserState:
    require_cold_plain(backend)
    if not isinstance(packet, CompactColdView) or packet.model_count != backend.physical_shard_count:
        raise D3ProtocolError('Compact cold-view schema or model count differs')
    if set(packet.static_digests) != {'x', 'y'} or not set(packet.static_overrides) <= {'x', 'y'}:
        raise D3ProtocolError('Compact static input schema differs')
    data = copy.copy(backend._data)
    for name, value in packet.data_fields.items():
        if name in ('x', 'y'):
            raise D3ProtocolError('Static input supplied in mutable field set')
        setattr(data, name, value)
    cache = backend_digests(backend)
    for name in ('x', 'y'):
        value = packet.static_overrides.get(name, getattr(backend._data, name))
        if cache.digest(name, value) != packet.static_digests[name]:
            raise D3ProtocolError('Resident static input bytes differ: ' + name)
        setattr(data, name, value)
    # The exact registered cold training rule never dereferences old models.
    # Slots retain the physical count for normalized owner-history checks.
    return GraphEraserState(data=data, shard_models=(None,) * packet.model_count, **packet.state_fields)
