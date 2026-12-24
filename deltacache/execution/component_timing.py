"""Non-overlapping phase timers for component_engine."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import torch

from deltacache.workloads.stream_cells import CellSpec


class PhaseRecorder:
    """Collect CPU monotonic and optional CUDA time inside one arm timer."""

    _OVERLAPPING_PHASES = frozenset({"candidate_build_individual"})

    def __init__(self, spec: CellSpec, arm: str, repeat: int, device: torch.device) -> None:
        self.spec = spec
        self.arm = arm
        self.repeat = repeat
        self.device = device
        self.rows: list[dict[str, object]] = []

    @contextmanager
    def measure(self, step: int, phase: str) -> Iterator[None]:
        start_event: torch.cuda.Event | None = None
        end_event: torch.cuda.Event | None = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        started_ns = time.monotonic_ns()
        try:
            yield
        finally:
            duration_ns = time.monotonic_ns() - started_ns
            cuda_seconds: float | str = ""
            if self.device.type == "cuda":
                assert start_event is not None and end_event is not None
                end_event.record()
                torch.cuda.synchronize(self.device)
                cuda_seconds = float(start_event.elapsed_time(end_event)) / 1000.0
            self.rows.append(self._row(step, phase, duration_ns, cuda_seconds))

    def close(self, elapsed_ns: int, cuda_seconds: float, *, residual_step: int) -> None:
        exclusive_rows = [
            row for row in self.rows if row["phase"] not in self._OVERLAPPING_PHASES
        ]
        measured_ns = sum(int(row["duration_ns"]) for row in exclusive_rows)
        residual_ns = max(0, int(elapsed_ns) - measured_ns)
        measured_cuda = sum(
            float(row["cuda_seconds"])
            for row in exclusive_rows
            if row["cuda_seconds"] != ""
        )
        residual_cuda: float | str = ""
        if self.device.type == "cuda":
            residual_cuda = max(0.0, float(cuda_seconds) - measured_cuda)
        if residual_ns or residual_cuda not in {"", 0.0}:
            self.rows.append(
                self._row(residual_step, "other", residual_ns, residual_cuda)
            )

    def record_host(self, step: int, phase: str, duration_ns: int) -> None:
        """Record an already measured host duration without creating CUDA events."""

        if duration_ns < 0:
            raise ValueError("phase duration must be non-negative")
        self.rows.append(self._row(step, phase, duration_ns, ""))

    def _row(
        self,
        step: int,
        phase: str,
        duration_ns: int,
        cuda_seconds: float | str,
    ) -> dict[str, object]:
        return {
            "cell_id": self.spec.cell_id,
            "arm": self.arm,
            "repeat": self.repeat,
            "step": step,
            "phase": phase,
            "duration_ns": duration_ns,
            "cuda_seconds": cuda_seconds,
        }
