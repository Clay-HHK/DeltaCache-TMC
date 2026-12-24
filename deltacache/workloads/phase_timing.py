"""Per-arm monotonic and CUDA measurement helper."""

from __future__ import annotations

import time

import torch


class ArmTimer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.started_ns = 0
        self.elapsed_ns = 0
        self.cuda_seconds = 0.0
        self.peak_bytes = 0
        self._start_event: torch.cuda.Event | None = None
        self._end_event: torch.cuda.Event | None = None

    def __enter__(self) -> "ArmTimer":
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        self.started_ns = time.monotonic_ns()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.elapsed_ns = time.monotonic_ns() - self.started_ns
        if self.device.type == "cuda":
            assert self._start_event is not None and self._end_event is not None
            self._end_event.record()
            torch.cuda.synchronize(self.device)
            self.cuda_seconds = float(self._start_event.elapsed_time(self._end_event)) / 1000.0
            self.peak_bytes = int(torch.cuda.max_memory_allocated(self.device))

