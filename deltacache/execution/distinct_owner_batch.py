#!/usr/bin/env python3
"""Distinct-owner batch scheduler: the fixed-window baseline and its speculative counterpart."""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import window_variants as ablation
from deltacache.execution.launch_ready_pool import LaunchReadyPool
from deltacache.workloads.seed_registry import WORKLOADS, load_registry

common, pilot = native.common, native.pilot
ARMS = ('legacy_parallel', 'method')


def check_method_lock(path: Path) -> dict:
    # The lock names the method only; source files are not hash-bound so a failed
    # unit can be fixed and rerun without re-locking.
    lock = json.loads(path.read_text())
    if lock.get('status') != 'LOCKED' or lock.get('method') not in ('full', 'no_new'):
        raise ValueError('A LOCKED full/no_new method record is required before confirmation')
    return lock


def execute(backend, parent, requests, queries, arm: str, method: str, pool, reference=None):
    if arm == 'legacy_parallel':
        pool.eager_start = False
        return native.execute(backend, parent, requests, queries, 'legacy_parallel', pool, reference)
    if arm != 'method' or method not in ('full', 'no_new'):
        raise ValueError('Invalid confirmation arm/method')
    return ablation.execute(backend, parent, requests, queries, method, pool, reference)
