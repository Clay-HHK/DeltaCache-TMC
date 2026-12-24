"""Deterministic GraphRevoker GPA and optimal-aggregation mathematics.

This module extracts only the method-specific numerical core.  It deliberately
does not import OpenGU's ``Shard_based_pipeline``, persistence helpers, global
argument dictionary, logger, CUDA/CuPy scaffolding, or mutable aggregator.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Sequence

import torch
import torch.nn.functional as functional
from torch import nn
from torch_geometric.nn import SAGEConv

from .common import set_deterministic_seed


class GpaPartitioner(nn.Module):
    """Two-layer GraphSAGE partition network from ``partition_gpa.py:53-75``."""

    def __init__(self, input_dim: int, hidden_dim: int, num_shards: int) -> None:
        super().__init__()
        self.convolution_1 = SAGEConv(input_dim, hidden_dim)
        self.convolution_2 = SAGEConv(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(0.0),
            nn.GELU(),
            nn.Linear(hidden_dim, num_shards),
        )

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        hidden = functional.gelu(self.convolution_1(features, edge_index))
        hidden = functional.gelu(self.convolution_2(hidden, edge_index))
        return functional.softmax(self.classifier(hidden), dim=1)


def node_embeddings_from_model(
    model: nn.Module,
    data: object,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Return train-node log posteriors as in ``node_embedding.py:21-44``.

    OpenGU trains a node classifier once and uses its train-node log-softmax
    outputs as the GPA features.  The caller owns that parent-only training;
    this function is a stateless extraction of the embedding operation.
    """

    working_model = copy.deepcopy(model).to(device).eval()
    features = data.x.detach().to(device)
    edges = data.edge_index.detach().to(device)
    train_mask = data.train_mask.detach().to(device)
    with torch.no_grad():
        embeddings = functional.log_softmax(
            working_model(features, edges)[train_mask],
            dim=1,
        )
    return embeddings.detach().cpu().to(torch.float32).contiguous()


def _train_induced_edges(data: object, train_nodes: torch.Tensor) -> torch.Tensor:
    node_count = int(data.num_nodes)
    mapping = torch.full((node_count,), -1, dtype=torch.int64)
    mapping[train_nodes] = torch.arange(len(train_nodes), dtype=torch.int64)
    edges = data.edge_index.detach().cpu().to(torch.int64)
    keep = (mapping[edges[0]] >= 0) & (mapping[edges[1]] >= 0)
    return mapping[edges[:, keep]].contiguous()


def _gpa_loss(
    partition: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Sparse form of the cut/entropy/balance objective at ``partition_gpa.py:117-140``.

    It is algebraically the source's ``ncut_loss`` (lines 213-219),
    ``LabelEntropyLoss`` (lines 40-51), and ``eff_norm`` (lines 221-229),
    without materializing the source's dense ``N x N`` adjacency.
    """

    source, target = edge_index
    node_count, _num_shards = partition.shape
    degrees = torch.bincount(source, minlength=node_count).to(partition.dtype)
    gamma = torch.sum(partition * degrees.unsqueeze(1), dim=0).clamp_min(1e-12)
    cut = torch.sum(
        (partition[source] / gamma.unsqueeze(0)) * (1.0 - partition[target])
    )

    one_hot = functional.one_hot(labels, num_classes=num_classes).to(partition.dtype)
    shard_samples = partition.transpose(0, 1) @ one_hot + 1e-5
    shard_distributions = shard_samples / shard_samples.sum(dim=1, keepdim=True)
    entropy = torch.sum(
        torch.mean(-shard_distributions * torch.log(shard_distributions), dim=1)
    )

    shard_nodes = partition.sum(dim=0)
    edge_count = max(1, int(edge_index.shape[1]))
    shard_edges = (partition[source] * partition[target]).sum(dim=0)
    balance = torch.sum(
        (
            (shard_nodes / node_count).square()
            * (shard_edges / edge_count).clamp_min(0.0)
        )
        .clamp_min(0.0)
        .pow(1.0 / 3.0)
    )
    return cut + entropy * 1e-3 + balance * 1e-3


def capacity_capped_assignment(
    scores: torch.Tensor,
    *,
    shard_size_delta: float,
) -> torch.Tensor:
    """Convert GPA scores to nonempty capacity-capped shard ids.

    This extracts the capacity rule and smallest-shard fallback from
    ``partition_gpa.py:146-178``.  D3 additionally requires every one of its
    twenty model slots to own training data, so one highest-scoring distinct
    node is reserved per shard before the remaining source-style greedy pass.
    """

    if scores.ndim != 2 or scores.dtype is not torch.float32:
        raise TypeError("GPA scores must be a two-dimensional float32 tensor")
    if scores.device.type != "cpu" or not torch.isfinite(scores).all():
        raise ValueError("GPA scores must be finite CPU values")
    node_count, num_shards = scores.shape
    if node_count < num_shards:
        raise ValueError("GPA requires at least one train node per shard")
    if shard_size_delta < 0.0:
        raise ValueError("shard_size_delta must be non-negative")
    capacity = max(
        math.ceil(node_count / num_shards),
        math.ceil(node_count / num_shards + node_count * shard_size_delta),
    )
    result = torch.full((node_count,), -1, dtype=torch.int64)
    counts = [0 for _ in range(num_shards)]
    available = set(range(node_count))

    # D3's nonempty-slot invariant is deterministic: shard id then score then
    # node id.  This is the only strengthening of the OpenGU postprocessing.
    for shard_id in range(num_shards):
        selected = min(
            available,
            key=lambda node: (-float(scores[node, shard_id]), node),
        )
        result[selected] = shard_id
        counts[shard_id] += 1
        available.remove(selected)

    ordered_nodes = sorted(
        available,
        key=lambda node: (-float(scores[node].max()), node),
    )
    for node in ordered_nodes:
        preferences = sorted(
            range(num_shards),
            key=lambda shard: (-float(scores[node, shard]), shard),
        )
        selected = next(
            (shard for shard in preferences if counts[shard] < capacity),
            min(range(num_shards), key=lambda shard: (counts[shard], shard)),
        )
        result[node] = selected
        counts[selected] += 1
    if (result < 0).any() or any(count == 0 for count in counts):
        raise RuntimeError("GPA postprocessing failed to fill every shard")
    return result


def gpa_partition(
    data: object,
    train_embeddings: torch.Tensor,
    *,
    num_shards: int,
    seed: int,
    epochs: int = 10,
    hidden_channels: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    shard_size_delta: float = 0.005,
) -> torch.Tensor:
    """Learn and return one frozen GPA owner assignment.

    The partition network and ten-epoch AdamW optimization follow
    ``partition_gpa.py:92-140``.  Inference and capacity-capped assignment
    follow lines 146-178.  Training uses the full induced train graph rather
    than the source's shuffled ``NeighborLoader``, making parent creation
    deterministic and avoiding loader-owned mutable RNG state.
    """

    train_nodes = torch.sort(
        data.train_mask.detach().cpu().nonzero(as_tuple=True)[0]
    ).values.to(torch.int64)
    if len(train_nodes) < num_shards:
        raise ValueError("GPA requires at least one train node per shard")
    if train_embeddings.shape[0] != len(train_nodes):
        raise ValueError("GPA embeddings must align with sorted train nodes")
    if epochs <= 0 or hidden_channels <= 0 or learning_rate <= 0.0:
        raise ValueError("GPA optimization parameters must be positive")
    embeddings = train_embeddings.detach().cpu().to(torch.float32).contiguous()
    labels = data.y.detach().cpu()[train_nodes].to(torch.int64)
    edges = _train_induced_edges(data, train_nodes)
    set_deterministic_seed(seed)
    model = GpaPartitioner(embeddings.shape[1], hidden_channels, num_shards)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    model.train()
    num_classes = int(data.y.detach().cpu().max().item()) + 1
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        partition = model(embeddings, edges)
        loss = _gpa_loss(partition, edges, labels, num_classes)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = model(embeddings, edges).detach().cpu().to(torch.float32).contiguous()
    train_assignment = capacity_capped_assignment(
        scores,
        shard_size_delta=shard_size_delta,
    )
    assignment = torch.full((int(data.num_nodes),), -1, dtype=torch.int64)
    assignment[train_nodes] = train_assignment
    return assignment.contiguous()


def collect_model_posteriors(
    models: Sequence[nn.Module],
    data: object,
    *,
    device: torch.device,
    node_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate each parent shard model on one shared frozen node sample.

    This is the in-memory extraction of ``optimal_aggregator.py:31-87``:
    every shard model produces a posterior for the same selected nodes.
    """

    if not models:
        raise ValueError("optimal aggregation requires at least one shard model")
    selected = node_ids.detach().cpu().to(torch.int64).contiguous()
    if (
        selected.ndim != 1
        or len(selected) == 0
        or len(torch.unique(selected)) != len(selected)
    ):
        raise ValueError("optimal aggregation sample must contain distinct node ids")
    if int(selected.min()) < 0 or int(selected.max()) >= int(data.num_nodes):
        raise ValueError("optimal aggregation sample contains an invalid node id")
    posteriors: list[torch.Tensor] = []
    mapping = torch.full((int(data.num_nodes),), -1, dtype=torch.int64)
    mapping[selected] = torch.arange(len(selected), dtype=torch.int64)
    original_edges = data.edge_index.detach().cpu().to(torch.int64)
    keep = (mapping[original_edges[0]] >= 0) & (mapping[original_edges[1]] >= 0)
    edges = mapping[original_edges[:, keep]].to(device)
    features = data.x.detach().cpu()[selected].to(device)
    for model in models:
        working = copy.deepcopy(model).to(device).eval()
        with torch.no_grad():
            posterior = functional.softmax(working(features, edges), dim=1)
        posteriors.append(posterior.detach().cpu().to(torch.float32).contiguous())
    return torch.stack(posteriors, dim=0).contiguous()


def deterministic_optimal_sample(
    train_mask: torch.Tensor,
    *,
    sample_limit: int,
    seed: int,
) -> torch.Tensor:
    """Freeze OpenGU's random train sample (``optimal_aggregator.py:46-58``)."""

    train_nodes = torch.sort(
        train_mask.detach().cpu().nonzero(as_tuple=True)[0]
    ).values.to(torch.int64)
    if sample_limit <= 0:
        raise ValueError("optimal sample limit must be positive")
    size = min(sample_limit, len(train_nodes))
    generator = torch.Generator().manual_seed(seed)
    selected = train_nodes[torch.randperm(len(train_nodes), generator=generator)[:size]]
    return torch.sort(selected).values.contiguous()


def fit_optimal_weights(
    posteriors: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int = 20,
    learning_rate: float = 1e-3,
) -> torch.Tensor:
    """Learn nonnegative normalized scalar weights once at parent creation.

    Initialization, Adam, clamping, best-loss retention, normalization, and
    the CE-plus-L2 objective are extracted from
    ``optimal_aggregator.py:89-133``.  A deterministic full-batch step replaces
    its shuffled ``DataLoader``; callers persist only the returned CPU float32
    bytes and never retain this optimizer.
    """

    if posteriors.ndim != 3 or posteriors.dtype is not torch.float32:
        raise TypeError(
            "posteriors must have shape [shards,nodes,classes] and float32 dtype"
        )
    if posteriors.device.type != "cpu" or not torch.isfinite(posteriors).all():
        raise ValueError("posteriors must be finite CPU values")
    if labels.shape != (posteriors.shape[1],):
        raise ValueError("optimal labels must align with posterior nodes")
    if epochs <= 0 or learning_rate <= 0.0:
        raise ValueError("optimal aggregation parameters must be positive")
    shard_count = int(posteriors.shape[0])
    weights = nn.Parameter(
        torch.full((shard_count,), 1.0 / shard_count, dtype=torch.float32)
    )
    optimizer = torch.optim.Adam([weights], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[5000, 10000],
        gamma=0.05,
    )
    best_loss = float("inf")
    best_weights = weights.detach().clone()
    target = labels.detach().cpu().to(torch.int64)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        aggregate = torch.zeros_like(posteriors[0])
        for shard_id in range(shard_count):
            aggregate = aggregate + weights[shard_id] * posteriors[shard_id]
        loss = functional.cross_entropy(functional.softmax(aggregate, dim=1), target)
        loss = loss + torch.sqrt(torch.sum(weights.square()))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            weights.clamp_(min=0.0)
        scheduler.step()
        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best_weights = weights.detach().clone()
    total = best_weights.sum()
    if not torch.isfinite(total) or float(total) <= 0.0:
        raise RuntimeError("optimal aggregation produced invalid weights")
    return (best_weights / total).detach().cpu().to(torch.float32).contiguous()


def validate_frozen_weights(weights: torch.Tensor, *, shard_count: int) -> torch.Tensor:
    """Validate canonical immutable bytes before every weighted ensemble."""

    if not isinstance(weights, torch.Tensor) or weights.shape != (shard_count,):
        raise ValueError("frozen GraphRevoker weights must match the shard count")
    if weights.device.type != "cpu" or weights.dtype is not torch.float32:
        raise TypeError("frozen GraphRevoker weights must be CPU float32")
    if not weights.is_contiguous() or not torch.isfinite(weights).all():
        raise ValueError("frozen GraphRevoker weights must be finite and contiguous")
    if (weights < 0).any() or not torch.isclose(
        weights.sum(),
        torch.tensor(1.0, dtype=torch.float32),
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError(
            "frozen GraphRevoker weights must be nonnegative and sum to one"
        )
    return weights


def frozen_weights_digest(weights: torch.Tensor) -> str:
    """Hash canonical GraphRevoker weight bytes under a method-specific domain."""

    validated = validate_frozen_weights(weights, shard_count=len(weights))
    payload = b"graphrevoker-optimal-weights/v1\0" + len(validated).to_bytes(8, "big")
    payload += validated.detach().numpy().astype("<f4", copy=False).tobytes(order="C")
    return hashlib.sha256(payload).hexdigest()


def weighted_aggregate(
    posteriors: Sequence[torch.Tensor],
    weights: torch.Tensor,
) -> torch.Tensor:
    """Fixed-order weighted sum from ``aggregator.py:108-128``."""

    if not posteriors:
        raise ValueError("weighted aggregation requires shard posteriors")
    validated = validate_frozen_weights(weights, shard_count=len(posteriors))
    result = posteriors[0] * validated[0].to(posteriors[0].device)
    for shard_id in range(1, len(posteriors)):
        if posteriors[shard_id].shape != result.shape:
            raise ValueError("all shard posteriors must have the same shape")
        result = result + posteriors[shard_id] * validated[shard_id].to(result.device)
    return result


__all__ = [
    "GpaPartitioner",
    "capacity_capped_assignment",
    "collect_model_posteriors",
    "deterministic_optimal_sample",
    "fit_optimal_weights",
    "frozen_weights_digest",
    "gpa_partition",
    "node_embeddings_from_model",
    "validate_frozen_weights",
    "weighted_aggregate",
]
