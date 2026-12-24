"""Torch graph-state transitions and parameter-layout guards."""

from __future__ import annotations

import hashlib


def parameter_layout_fingerprint(model) -> str:
    payload = "\n".join(
        f"{name}|{tuple(parameter.shape)}|{parameter.dtype}"
        for name, parameter in model.named_parameters()
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def model_fingerprint(model) -> str:
    digest = hashlib.sha256(parameter_layout_fingerprint(model).encode())
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def flatten_parameters(model):
    import torch

    values = [parameter.detach().reshape(-1).cpu() for parameter in model.parameters()]
    return torch.cat(values) if values else torch.empty(0)


def apply_flat_delta(model, delta) -> None:
    import torch

    flat = delta.detach().reshape(-1)
    expected = sum(parameter.numel() for parameter in model.parameters())
    if flat.numel() != expected:
        raise ValueError(f"parameter delta length {flat.numel()} != expected {expected}")
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            parameter.add_(flat[offset : offset + count].to(parameter.device).view_as(parameter))
            offset += count
    if offset != flat.numel():
        raise RuntimeError("parameter delta was not consumed exactly")


def delete_node(data, target_node: int):
    """Remove incident edges and all split membership while preserving node IDs."""

    import torch

    if target_node < 0 or target_node >= int(data.num_nodes):
        raise ValueError("target node is outside the graph")
    updated = data.clone()
    edge_keep = (updated.edge_index[0] != target_node) & (updated.edge_index[1] != target_node)
    original_edges = int(updated.edge_index.shape[1])
    updated.edge_index = updated.edge_index[:, edge_keep]
    for attribute in ("edge_attr", "edge_weight"):
        value = getattr(updated, attribute, None)
        if value is not None and len(value) == original_edges:
            setattr(updated, attribute, value[edge_keep])
    for mask_name in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(updated, mask_name, None)
        if mask is not None:
            mask = mask.clone()
            mask[target_node] = False
            setattr(updated, mask_name, mask)
    deleted_mask = getattr(updated, "deleted_mask", None)
    if deleted_mask is None:
        deleted_mask = torch.zeros(int(updated.num_nodes), dtype=torch.bool)
    else:
        deleted_mask = deleted_mask.clone().cpu()
    deleted_mask[target_node] = True
    updated.deleted_mask = deleted_mask
    if ((updated.edge_index[0] == target_node) | (updated.edge_index[1] == target_node)).any():
        raise RuntimeError("node deletion left an incident edge")
    return updated


def preindex_shard_edges(edge_index, shard_assignment, num_shards: int):
    """Vectorized edge postings for repeated shard construction."""

    postings = []
    source_shards = shard_assignment[edge_index[0].cpu()]
    target_shards = shard_assignment[edge_index[1].cpu()]
    for shard_id in range(num_shards):
        postings.append((source_shards == shard_id) | (target_shards == shard_id))
    return tuple(postings)
