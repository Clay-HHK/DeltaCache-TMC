"""Stateless Graph Influence Function (GIF) update mathematics.

This module extracts only the node-classification influence update from the
vendored OpenGU ``gif`` pipeline.  It deliberately has no dependency on that
pipeline's trainer, CLI arguments, plotting, attack, or experiment state.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class GifHyperparameters:
    """OpenGU GIF approximation settings.

    Defaults are the values declared by the vendored OpenGU parser at ``parameter_parser.py``.
    """

    damping: float = 0.0
    scale: float = 1_000_000_000.0
    iteration_count: int = 100

    def __post_init__(self) -> None:
        if not math.isfinite(self.damping):
            raise ValueError("GIF damping must be finite")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("GIF scale must be finite and positive")
        if self.iteration_count <= 0:
            raise ValueError("GIF iteration_count must be positive")


@dataclass(frozen=True)
class GifNodeUnlearnInfo:
    """Node sets used by the OpenGU node-deletion gradient construction."""

    deleted_nodes: tuple[int, ...]
    influenced_nodes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.deleted_nodes:
            raise ValueError("GIF requires at least one deleted node")
        if any(node < 0 for node in (*self.deleted_nodes, *self.influenced_nodes)):
            raise ValueError("GIF node ids must be non-negative")
        if len(set(self.deleted_nodes)) != len(self.deleted_nodes):
            raise ValueError("GIF deleted_nodes must not contain duplicates")
        if len(set(self.influenced_nodes)) != len(self.influenced_nodes):
            raise ValueError("GIF influenced_nodes must not contain duplicates")
        if set(self.deleted_nodes) & set(self.influenced_nodes):
            raise ValueError("GIF deleted and influenced node sets must be disjoint")


GifGradientTuple = tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]


def _node_mask(node_count: int, nodes: tuple[int, ...], *, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(node_count, dtype=torch.bool, device=device)
    if nodes:
        indices = torch.tensor(nodes, dtype=torch.int64, device=device)
        if int(indices.max()) >= node_count:
            raise ValueError("GIF unlearning node id is outside the graph")
        mask[indices] = True
    return mask


def _cross_entropy_sum(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.any():
        return functional.cross_entropy(logits[mask], labels[mask], reduction="sum")
    # Keep a differentiable zero so autograd returns one zero tensor per model
    # parameter when the influenced-node set is empty.
    return logits.sum() * 0.0


def collect_node_gradients(
    model: torch.nn.Module,
    original_data: object,
    unlearned_data: object,
    unlearn_info: GifNodeUnlearnInfo,
) -> GifGradientTuple:
    """Collect ``(grad_all, grad_before, grad_after)`` for node unlearning.

    This is the node-classification branch of OpenGU
    ``gif.get_grad`` at ``gif.py:425-461``: the full training loss uses the
    original graph; the affected-before loss uses deleted plus influenced
    nodes on the original graph; and the affected-after loss uses influenced
    nodes on the graph after deletion.  All losses retain OpenGU's ``sum``
    reduction and second-order autograd graph.
    """

    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("GIF model has no trainable parameters")
    device = parameters[0].device
    before = copy.deepcopy(original_data).to(device)
    after = copy.deepcopy(unlearned_data).to(device)
    node_count = int(before.num_nodes)
    if int(after.num_nodes) != node_count:
        raise ValueError("GIF original and unlearned graphs must preserve node ids")
    if before.x.dtype != torch.float32 or after.x.dtype != torch.float32:
        raise TypeError("GIF graph features must remain torch.float32")

    logits_before = model(before.x, before.edge_index)
    logits_after = model(after.x, after.edge_index)
    train_mask = before.train_mask.to(device)
    affected_before = _node_mask(
        node_count,
        tuple((*unlearn_info.deleted_nodes, *unlearn_info.influenced_nodes)),
        device=device,
    )
    affected_after = _node_mask(
        node_count,
        unlearn_info.influenced_nodes,
        device=device,
    )
    labels_before = before.y.to(device)
    labels_after = after.y.to(device)
    loss_all = _cross_entropy_sum(logits_before, labels_before, train_mask)
    loss_before = _cross_entropy_sum(logits_before, labels_before, affected_before)
    loss_after = _cross_entropy_sum(logits_after, labels_after, affected_after)
    grad_all = torch.autograd.grad(loss_all, parameters, retain_graph=True, create_graph=True)
    grad_before = torch.autograd.grad(
        loss_before,
        parameters,
        retain_graph=True,
        create_graph=True,
    )
    grad_after = torch.autograd.grad(
        loss_after,
        parameters,
        retain_graph=True,
        create_graph=True,
    )
    return tuple(grad_all), tuple(grad_before), tuple(grad_after)


def hessian_vector_product(
    grad_all: tuple[torch.Tensor, ...],
    model_parameters: tuple[torch.nn.Parameter, ...],
    vector: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Return OpenGU's HVP from ``gif.hvps`` at ``gif.py:785-791``."""

    if not (len(grad_all) == len(model_parameters) == len(vector)):
        raise ValueError("GIF HVP inputs must have identical parameter layouts")
    element_product = sum(
        torch.sum(gradient * vector_element)
        for gradient, vector_element in zip(grad_all, vector, strict=True)
    )
    return tuple(
        torch.autograd.grad(element_product, model_parameters, create_graph=True)
    )


def approximate_parameter_update(
    model: torch.nn.Module,
    gradients: GifGradientTuple,
    hyperparameters: GifHyperparameters,
) -> tuple[torch.Tensor, ...]:
    """Estimate post-unlearning parameters using the OpenGU GIF loop.

    The operations intentionally follow ``gif.approxi`` at ``gif.py:751-783``
    line by line: ``v = grad_before - grad_after``; initialize the inverse-HVP
    estimate to the same difference; repeat the damped HVP recurrence; divide
    by ``scale``; and add the estimated change to each current parameter.
    """

    grad_all, grad_before, grad_after = gradients
    model_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    if not (
        len(grad_all)
        == len(grad_before)
        == len(grad_after)
        == len(model_parameters)
    ):
        raise ValueError("GIF gradients do not match the model parameter layout")
    influence = tuple(
        before - after
        for before, after in zip(grad_before, grad_after, strict=True)
    )
    estimate: tuple[torch.Tensor, ...] | list[torch.Tensor] = tuple(
        before - after
        for before, after in zip(grad_before, grad_after, strict=True)
    )
    for _ in range(hyperparameters.iteration_count):
        hvp = hessian_vector_product(grad_all, model_parameters, estimate)
        with torch.no_grad():
            estimate = [
                vector
                + (1.0 - hyperparameters.damping) * prior
                - curvature / hyperparameters.scale
                for vector, prior, curvature in zip(
                    influence,
                    estimate,
                    hvp,
                    strict=True,
                )
            ]
    parameter_change = [value / hyperparameters.scale for value in estimate]
    return tuple(
        parameter + change
        for parameter, change in zip(model_parameters, parameter_change, strict=True)
    )


def influence_update(
    model: torch.nn.Module,
    original_data: object,
    unlearned_data: object,
    unlearn_info: GifNodeUnlearnInfo,
    hyperparameters: GifHyperparameters,
) -> torch.nn.Module:
    """Apply one isolated GIF update without mutating any input object."""

    updated_model = copy.deepcopy(model)
    device = next(updated_model.parameters()).device
    updated_model.eval()
    gradients = collect_node_gradients(
        updated_model,
        original_data,
        unlearned_data,
        unlearn_info,
    )
    estimated = approximate_parameter_update(
        updated_model,
        gradients,
        hyperparameters,
    )
    with torch.no_grad():
        for parameter, value in zip(
            (item for item in updated_model.parameters() if item.requires_grad),
            estimated,
            strict=True,
        ):
            parameter.copy_(value)
    return updated_model.to(device)


__all__ = [
    "GifGradientTuple",
    "GifHyperparameters",
    "GifNodeUnlearnInfo",
    "approximate_parameter_update",
    "collect_node_gradients",
    "hessian_vector_product",
    "influence_update",
]
