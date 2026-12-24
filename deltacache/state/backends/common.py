"""Shared GCN, dataset, state, and prediction helpers."""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, SAGEConv

from ..graph_ops import flatten_parameters
from ..outputs import PredictionOutput


class GCN(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def embeddings(self, x, edge_index):
        first = self.conv1(x, edge_index).relu()
        first = functional.dropout(first, p=self.dropout, training=self.training)
        second = self.conv2(first, edge_index)
        return first, second

    def forward(self, x, edge_index):
        return self.embeddings(x, edge_index)[1]


class GraphSAGE(nn.Module):
    """Two-layer mean-aggregation GraphSAGE matching the GCN width convention."""

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, output_dim)

    def embeddings(self, x, edge_index):
        first = self.conv1(x, edge_index).relu()
        first = functional.dropout(first, p=self.dropout, training=self.training)
        second = self.conv2(first, edge_index)
        return first, second

    def forward(self, x, edge_index):
        return self.embeddings(x, edge_index)[1]


@dataclass
class GlobalState:
    dataset: str
    stream_id: str
    model: nn.Module
    data: object
    step: int
    graph_version: int
    model_version: int
    deleted_nodes: tuple[int, ...]
    seed: int


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def _apply_deterministic_split(data, *, seed: int = 2024, test_ratio: float = 0.2):
    """Attach one reproducible train/test split to datasets without masks."""

    node_count = int(data.num_nodes)
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(node_count, generator=generator)
    test_count = max(1, int(round(node_count * test_ratio)))
    test_mask = torch.zeros(node_count, dtype=torch.bool)
    test_mask[permutation[:test_count]] = True
    data.test_mask = test_mask
    data.train_mask = ~test_mask
    data.val_mask = torch.zeros(node_count, dtype=torch.bool)
    return data


def load_planetoid(
    dataset: str,
    data_root: str | Path,
    *,
    force_random_split: bool = False,
    split_seed: int = 2024,
):
    canonical = {"cora": "Cora", "pubmed": "PubMed", "cs": "CS"}.get(dataset.lower())
    if canonical is None:
        raise ValueError(f"unsupported diagnostic dataset: {dataset}")
    root = Path(data_root) / canonical
    processed_path = root / "processed" / "data.pt"
    if processed_path.is_file():
        loaded = torch.load(processed_path, map_location="cpu")
        if isinstance(loaded, tuple) and isinstance(loaded[0], dict):
            data = Data.from_dict(loaded[0])
            if force_random_split or not hasattr(data, "train_mask") or data.train_mask is None:
                data = _apply_deterministic_split(data, seed=split_seed)
            return data
        if isinstance(loaded, Data):
            if force_random_split or not hasattr(loaded, "train_mask") or loaded.train_mask is None:
                loaded = _apply_deterministic_split(loaded, seed=split_seed)
            return loaded
        raise ValueError(f"unsupported cached Planetoid payload: {processed_path}")
    if canonical == "CS":
        raise FileNotFoundError(
            f"verified offline CS cache is required at {processed_path}; network download disabled"
        )
    data = Planetoid(root=str(root), name=canonical)[0]
    if force_random_split:
        data = _apply_deterministic_split(data, seed=split_seed)
    return data


def new_model(
    data,
    hidden_channels: int,
    *,
    dropout: float = 0.0,
    model_arch: str = "gcn",
) -> nn.Module:
    architectures: dict[str, type[nn.Module]] = {
        "gcn": GCN,
        "sage": GraphSAGE,
    }
    try:
        model_class = architectures[model_arch]
    except KeyError as error:
        raise ValueError(f"unsupported model architecture: {model_arch!r}") from error
    return model_class(
        input_dim=int(data.num_features),
        hidden_dim=hidden_channels,
        output_dim=int(data.y.max().item()) + 1,
        dropout=dropout,
    )


def train_model(
    data,
    train_mask,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    hidden_channels: int,
    learning_rate: float = 0.01,
    weight_decay: float = 5e-4,
    dropout: float = 0.0,
    model_arch: str = "gcn",
):
    set_deterministic_seed(seed)
    model = new_model(
        data,
        hidden_channels,
        dropout=dropout,
        model_arch=model_arch,
    ).to(device)
    working_data = copy.deepcopy(data).to(device)
    mask = train_mask.to(device)
    if not mask.any():
        raise ValueError("cannot train a backend model with an empty train mask")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(working_data.x, working_data.edge_index)
        loss = functional.cross_entropy(logits[mask], working_data.y[mask])
        loss.backward()
        optimizer.step()
    return model.cpu()


def fine_tune_model(
    base_model: nn.Module,
    data,
    train_mask,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    learning_rate: float = 0.01,
    weight_decay: float = 5e-4,
):
    """Fine-tune an isolated checkpoint with a fresh deterministic optimizer."""

    if epochs <= 0:
        raise ValueError("fine-tune epochs must be positive")
    set_deterministic_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    working_data = copy.deepcopy(data).to(device)
    mask = train_mask.to(device)
    if not mask.any():
        raise ValueError("cannot fine-tune a backend model with an empty train mask")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(working_data.x, working_data.edge_index)
        loss = functional.cross_entropy(logits[mask], working_data.y[mask])
        loss.backward()
        optimizer.step()
    return model.cpu()


def initialize_global_state(
    *,
    dataset: str,
    data_root: str | Path,
    stream_id: str,
    seed: int,
    device: torch.device,
    train_epochs: int,
    hidden_channels: int,
) -> GlobalState:
    data = load_planetoid(dataset, data_root)
    model = train_model(
        data,
        data.train_mask,
        device=device,
        seed=seed,
        epochs=train_epochs,
        hidden_channels=hidden_channels,
    )
    return GlobalState(
        dataset=dataset.lower(),
        stream_id=stream_id,
        model=model,
        data=data.cpu(),
        step=0,
        graph_version=0,
        model_version=0,
        deleted_nodes=(),
        seed=seed,
    )


def clone_global_state(state: GlobalState) -> GlobalState:
    return copy.deepcopy(state)


def prediction_output(model, data, device: torch.device) -> PredictionOutput:
    working_model = copy.deepcopy(model).to(device).eval()
    working_data = copy.deepcopy(data).to(device)
    with torch.no_grad():
        probabilities = functional.softmax(
            working_model(working_data.x, working_data.edge_index), dim=1
        ).cpu()
    deleted = getattr(data, "deleted_mask", torch.zeros(int(data.num_nodes), dtype=torch.bool))
    eval_mask = data.test_mask.cpu() & ~deleted.cpu()
    if not eval_mask.any():
        raise ValueError("retained evaluation mask is empty")
    prediction = probabilities.argmax(dim=1)
    accuracy = float((prediction[eval_mask] == data.y.cpu()[eval_mask]).float().mean())
    return PredictionOutput(
        probabilities=probabilities.numpy(),
        parameters=flatten_parameters(model).numpy(),
        eval_mask=eval_mask.numpy(),
        accuracy=accuracy,
    )


def payload_bytes(tensors) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)
