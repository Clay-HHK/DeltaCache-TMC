"""Loaders for the evaluated graphs with a fixed 80/20 random split."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from deltacache.state.backends.common import load_planetoid


@dataclass(frozen=True)
class LoadedDataset:
    """A backend-ready graph and the manifest fields printed at load time."""

    data: Data
    manifest: dict[str, Any]


def _random_split(data: Data, *, seed: int, test_ratio: float = 0.2) -> Data:
    """Apply the same deterministic 80/20 policy used by the v15 backend."""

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


def _tensor_digest(data: Data) -> str:
    digest = hashlib.sha256()
    for name in ("x", "y", "edge_index", "train_mask", "test_mask"):
        tensor = getattr(data, name).detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tensor.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(b"\0" + tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _finalize(name: str, data: Data, *, split_seed: int, source: str) -> LoadedDataset:
    data = _random_split(data.cpu(), seed=split_seed)
    data.x = data.x.to(torch.float32).contiguous()
    data.y = data.y.view(-1).to(torch.int64).contiguous()
    data.edge_index = data.edge_index.to(torch.int64).contiguous()
    data.train_mask = data.train_mask.to(torch.bool).contiguous()
    data.test_mask = data.test_mask.to(torch.bool).contiguous()
    manifest: dict[str, Any] = {
        "dataset": name,
        "source": source,
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.shape[1]),
        "num_features": int(data.num_features),
        "num_classes": int(data.y.max().item()) + 1,
        "force_random_split": True,
        "dataset_split_seed": int(split_seed),
        "train_nodes": int(data.train_mask.sum().item()),
        "test_nodes": int(data.test_mask.sum().item()),
        "dataset_tensor_sha256": _tensor_digest(data),
    }
    data._e1_dataset_sha256 = manifest["dataset_tensor_sha256"]
    print(
        "DATASET "
        f"name={name} n={manifest['num_nodes']} edges={manifest['num_edges']} "
        f"features={manifest['num_features']} classes={manifest['num_classes']}"
    )
    return LoadedDataset(data=data, manifest=manifest)


def load_coauthor(name: str, root: str | Path, *, split_seed: int) -> LoadedDataset:
    from torch_geometric.datasets import Coauthor

    canonical = {"coauthor_cs": "CS", "coauthor_physics": "Physics"}.get(name)
    if canonical is None:
        raise ValueError(f"unsupported Coauthor dataset: {name}")
    data = Coauthor(root=str(Path(root) / name), name=canonical)[0]
    return _finalize(name, data, split_seed=split_seed, source=f"PyG Coauthor({canonical})")


def load_planetoid_cached(
    name: str,
    root: str | Path,
    *,
    split_seed: int,
) -> LoadedDataset:
    canonical = {"cora": "Cora", "pubmed": "PubMed"}.get(name)
    if canonical is None:
        raise ValueError(f"unsupported Planetoid dataset: {name}")
    processed = Path(root) / canonical / "processed" / "data.pt"
    if not processed.is_file():
        raise FileNotFoundError(
            f"{processed} not found; run: python -m experiments.download_data --data-root DIR"
        )
    data = load_planetoid(name, root, force_random_split=False)
    return _finalize(
        name,
        data,
        split_seed=split_seed,
        source=f"offline PyG Planetoid({canonical}) cache",
    )


def load_ogbn_arxiv(root: str | Path, *, split_seed: int) -> LoadedDataset:
    from ogb.nodeproppred import PygNodePropPredDataset

    dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=str(Path(root)))
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index, num_nodes=int(data.num_nodes))
    return _finalize(
        "ogbn_arxiv",
        data,
        split_seed=split_seed,
        source="OGB PygNodePropPredDataset(ogbn-arxiv), undirected",
    )


def load_synthetic_smoke(*, split_seed: int, seed: int = 20240718) -> LoadedDataset:
    generator = torch.Generator().manual_seed(seed)
    node_count = 200
    features = torch.randn((node_count, 8), generator=generator)
    labels = torch.randint(0, 3, (node_count,), generator=generator)
    raw_edges = torch.randint(0, node_count, (2, 900), generator=generator)
    raw_edges = raw_edges[:, raw_edges[0] != raw_edges[1]]
    edge_index = to_undirected(raw_edges, num_nodes=node_count)
    data = Data(x=features, y=labels, edge_index=edge_index, num_nodes=node_count)
    return _finalize(
        "synthetic_smoke",
        data,
        split_seed=split_seed,
        source=f"fixed synthetic graph seed={seed}",
    )


def load_dataset(
    name: str,
    root: str | Path,
    *,
    split_seed: int,
) -> LoadedDataset:
    if name in {"cora", "pubmed"}:
        return load_planetoid_cached(name, root, split_seed=split_seed)
    if name in {"coauthor_cs", "coauthor_physics"}:
        return load_coauthor(name, root, split_seed=split_seed)
    if name == "ogbn_arxiv":
        return load_ogbn_arxiv(root, split_seed=split_seed)
    if name == "synthetic_smoke":
        return load_synthetic_smoke(split_seed=split_seed)
    raise ValueError(f"unsupported dataset: {name}")
