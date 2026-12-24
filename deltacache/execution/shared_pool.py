#!/usr/bin/env python3
"""One worker pool shared by the fixed-window and sliding-window drivers, and the idle-GPU check."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import visible_window_driver
from deltacache.execution import sliding_window_driver
from deltacache.workloads.schedule_registry import SCHEDULE_REGISTRY
from deltacache.execution.sliding_window_pool import PipelinePool
from deltacache.execution.visible_window_pool import VisiblePool

common, pilot = native.common, native.pilot


class SharedPool(PipelinePool, VisiblePool):
    """One set of worker processes for both drivers; their bookkeeping is disjoint."""


def idle_gpus() -> list:
    rows = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                           '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
    values = [tuple(int(x) for x in row.split(',')) for row in rows.strip().splitlines()]
    if len(values) < 4 or any(memory > 100 or util > 0 for _, memory, util in values[:4]):
        raise RuntimeError(f'GPUs not idle before pilot: {values}')
    return values
