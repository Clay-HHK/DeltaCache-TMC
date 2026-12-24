"""Independent cached-versus-fresh fidelity metrics."""

from __future__ import annotations

import numpy as np

from .outputs import FidelityMetrics, PredictionOutput


def _normalize_probabilities(probabilities: np.ndarray, eps: float) -> np.ndarray:
    values = np.clip(np.asarray(probabilities, dtype=float), eps, None)
    return values / np.maximum(values.sum(axis=1, keepdims=True), eps)


def mean_jensen_shannon(
    first: np.ndarray,
    second: np.ndarray,
    mask: np.ndarray,
    *,
    eps: float = 1e-12,
) -> float:
    """Mean Jensen-Shannon divergence on selected prediction rows."""

    selected = np.asarray(mask, dtype=bool)
    if not selected.any():
        raise ValueError("fidelity mask must select at least one node")
    p = _normalize_probabilities(first[selected], eps)
    q = _normalize_probabilities(second[selected], eps)
    midpoint = 0.5 * (p + q)
    kl_p = np.sum(p * (np.log(p) - np.log(midpoint)), axis=1)
    kl_q = np.sum(q * (np.log(q) - np.log(midpoint)), axis=1)
    return float(np.mean(0.5 * (kl_p + kl_q)))


def compare_outputs(
    cached: PredictionOutput,
    fresh: PredictionOutput,
    *,
    eps: float = 1e-12,
) -> FidelityMetrics:
    """Compare two outputs produced from clones of the same current state."""

    if cached.probabilities.shape != fresh.probabilities.shape:
        raise ValueError("cached and fresh probability shapes differ")
    if cached.parameters.shape != fresh.parameters.shape:
        raise ValueError("cached and fresh parameter layouts differ")
    mask = np.asarray(cached.eval_mask, dtype=bool) & np.asarray(fresh.eval_mask, dtype=bool)
    jsd = mean_jensen_shannon(cached.probabilities, fresh.probabilities, mask, eps=eps)
    disagreement = float(
        np.mean(
            cached.probabilities[mask].argmax(axis=1) != fresh.probabilities[mask].argmax(axis=1)
        )
    )
    denominator = max(float(np.linalg.norm(fresh.parameters)), eps)
    parameter_relative_l2 = float(
        np.linalg.norm(cached.parameters - fresh.parameters) / denominator
    )
    return FidelityMetrics(
        mean_jsd=max(0.0, jsd),
        prediction_disagreement=max(0.0, disagreement),
        parameter_relative_l2=max(0.0, parameter_relative_l2),
        retain_accuracy_gap=abs(float(cached.accuracy) - float(fresh.accuracy)),
    )
