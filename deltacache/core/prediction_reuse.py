"""Exact per-owner inference memoization for the plain mean ensemble.

Keys cover actual model/input bytes, so forks, restarts and in-place changes
cannot silently reuse an old prediction. Hash/key costs belong inside timing.
"""
from __future__ import annotations

import torch

from deltacache.state.graph_ops import flatten_parameters
from deltacache.state.outputs import PredictionOutput
from .adapter import D3ProtocolError
from .canonical import model_fingerprint
from .cold_prefix import require_cold_plain
from .content_cache import backend_digests


_CHECKSUM_WEIGHTS: dict = {}


def value_checksum(value: torch.Tensor) -> tuple:
    """Exact integer checksum of a cached prediction, computed on its device.

    The float32 words are read as int32; the plain and position-weighted int64 sums detect any
    changed, zeroed or swapped element of the stored value. Integer addition is exact and order
    independent, so the checksum is deterministic on GPU."""
    words = value.detach().contiguous().view(torch.int32).reshape(-1).to(torch.int64)
    key = (words.numel(), str(words.device))
    if key not in _CHECKSUM_WEIGHTS:
        _CHECKSUM_WEIGHTS[key] = torch.arange(1, words.numel() + 1, dtype=torch.int64, device=words.device)
    return int(words.sum().item()), int((words * _CHECKSUM_WEIGHTS[key]).sum().item())


class ExactOwnerPredictionCache:
    def __init__(self, backend: object) -> None:
        require_cold_plain(backend)
        if getattr(backend,"d3_prediction_semantics",None)!="e1-mean-probabilities/v1":
            raise TypeError("Prediction reuse requires the mean-ensemble semantics")
        self.backend = backend
        self.entries: dict[int,tuple] = {}
        self.model_evaluations = 0
        self.feature_entry = None

    @property
    def payload_bytes(self) -> int:
        return sum(entry[1].numel()*entry[1].element_size() for entry in self.entries.values())

    def _store(self, owner: int, key: tuple, value: torch.Tensor) -> None:
        self.entries[owner] = (key, value, value_checksum(value))

    def _load(self, owner: int) -> torch.Tensor:
        """Return a cached owner prediction after verifying its stored checksum (fail-stop)."""
        key, value, checksum = self.entries[owner]
        if value_checksum(value) != checksum:
            raise D3ProtocolError("Owner prediction cache value integrity failure")
        return value

    def output(self, state: object) -> PredictionOutput:
        backend = self.backend
        assignment = state.shard_assignment.detach().cpu()
        test_mask = state.data.test_mask.detach().cpu()
        edges = state.data.edge_index.detach().cpu()
        digests = backend_digests(backend)
        feature_key = digests.digest('x',state.data.x)
        device_key = (feature_key,str(backend.device))
        if self.feature_entry is None or self.feature_entry[0] != device_key:
            self.feature_entry = (device_key,state.data.x.detach().to(backend.device,copy=True))
        features = self.feature_entry[1]
        models = state.shard_models[:backend.active_shard_count]
        probabilities = torch.zeros((int(state.data.num_nodes),int(state.data.y.max().item())+1),device=backend.device)
        for owner,model in enumerate(models):
            allowed = (assignment==owner) | test_mask
            shard_edges = edges[:,allowed[edges[0]] & allowed[edges[1]]]
            key = (feature_key,digests.digest(('prediction_edges',owner),shard_edges),model_fingerprint(model),str(backend.device))
            entry = self.entries.get(owner)
            if entry is None or entry[0]!=key:
                with torch.no_grad():
                    value = torch.nn.functional.softmax(backend._functional_model_output(
                        model,features,shard_edges.to(backend.device)),dim=1)
                self._store(owner,key,value)
                self.model_evaluations+=1
            probabilities += self._load(owner)
        probabilities /= len(models)
        deleted = getattr(state.data,"deleted_mask",torch.zeros(int(state.data.num_nodes),dtype=torch.bool))
        eval_mask = test_mask & ~deleted.detach().cpu()
        probabilities = probabilities.cpu()
        accuracy = float((probabilities.argmax(dim=1)[eval_mask]==state.data.y.detach().cpu()[eval_mask]).float().mean())
        parameters = torch.cat([flatten_parameters(model) for model in models]).numpy()
        return PredictionOutput(probabilities=probabilities.numpy(),parameters=parameters,
                                eval_mask=eval_mask.numpy(),accuracy=accuracy)
