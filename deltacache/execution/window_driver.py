#!/usr/bin/env python3
"""Fixed-window driver that binds the transactional cold-prefix service for one run."""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution.launch_ready_pool import LaunchReadyPool
from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache

ARMS = ('legacy_parallel', 'v4b', 'transactional')
FACTORIAL_ARMS = ('v4b', 'context_only', 'launch_only', 'transactional')
ARM_OPTIONS = {
    'legacy_parallel': dict(view=False, launch=False),
    'v4b': dict(view=False, launch=False),
    'context_only': dict(view=True, launch=False),
    'launch_only': dict(view=False, launch=True),
    'transactional': dict(view=True, launch=True),
}
ORIGINAL_CONTROLLER = native.ColdPrefixDeltaCache


@contextmanager
def controller(arm):
    prior = native.ColdPrefixDeltaCache
    native.ColdPrefixDeltaCache = (TransactionalColdPrefixDeltaCache
                                 if ARM_OPTIONS[arm]['view'] else ORIGINAL_CONTROLLER)
    try:
        yield
    finally:
        native.ColdPrefixDeltaCache = prior


def execute(backend, parent, requests, queries, arm, pool, reference=None):
    pool.eager_start = ARM_OPTIONS[arm]['launch']
    with controller(arm):
        return native.execute(backend, parent, requests, queries,
            'legacy_parallel' if arm == 'legacy_parallel' else 'optimized_delta',
            pool, reference, transport='compact')
