"""Exact byte comparison before reusing a digest; no tensor-version shortcut."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Hashable

import numpy as np
import torch

from .canonical import canonical_json_bytes


class ExactTensorDigests:
    """Bounded immutable byte snapshots, including NumPy/.data write detection.

    Comparing every byte is much cheaper than repeating SHA256 on the same
    large feature matrix. A cache hit still inspects the actual current bytes;
    an object id or a PyTorch version counter alone never authorizes a hit.
    """

    def __init__(self, max_entries: int = 96) -> None:
        if max_entries < 1:
            raise ValueError('Digest cache requires a positive entry limit')
        self.max_entries = max_entries
        self.entries: OrderedDict[Hashable, tuple] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def digest(self, role: Hashable, tensor: torch.Tensor) -> str:
        value = tensor.detach().cpu().contiguous()
        layout = (str(value.dtype), tuple(value.shape))
        array = value.numpy().reshape(-1).view(np.uint8)
        old = self.entries.get(role)
        if old is not None and old[0] == layout and np.array_equal(array, old[1]):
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

    @property
    def snapshot_bytes(self) -> int:
        return sum(entry[1].nbytes for entry in self.entries.values())


def backend_digests(backend: object) -> ExactTensorDigests:
    cache = getattr(backend, '_cold_tensor_digests', None)
    if cache is None:
        cache = ExactTensorDigests()
        backend._cold_tensor_digests = cache
    return cache
