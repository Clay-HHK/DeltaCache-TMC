"""Backend-neutral prediction records used by fidelity metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PredictionOutput:
    """Probabilities and parameters emitted by one backend transition."""

    probabilities: np.ndarray
    parameters: np.ndarray
    eval_mask: np.ndarray
    accuracy: float

    def __post_init__(self) -> None:
        probabilities = np.asarray(self.probabilities, dtype=float)
        parameters = np.asarray(self.parameters, dtype=float)
        eval_mask = np.asarray(self.eval_mask, dtype=bool)
        if probabilities.ndim != 2:
            raise ValueError("probabilities must have shape (num_nodes, num_classes)")
        if parameters.ndim != 1:
            raise ValueError("parameters must be a flat vector")
        if eval_mask.ndim != 1 or len(eval_mask) != len(probabilities):
            raise ValueError("eval_mask must match the probability rows")
        if not np.isfinite(probabilities).all() or not np.isfinite(parameters).all():
            raise ValueError("backend output must contain only finite values")
        if not math.isfinite(self.accuracy):
            raise ValueError("accuracy must be finite")


@dataclass(frozen=True)
class FidelityMetrics:
    """Continuous paired cached/fresh measurements."""

    mean_jsd: float
    prediction_disagreement: float
    parameter_relative_l2: float
    retain_accuracy_gap: float

    def __post_init__(self) -> None:
        values = (
            self.mean_jsd,
            self.prediction_disagreement,
            self.parameter_relative_l2,
            self.retain_accuracy_gap,
        )
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("fidelity metrics must be finite and non-negative")
