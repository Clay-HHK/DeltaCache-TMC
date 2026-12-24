#!/usr/bin/env python3
"""Outcome-independent registration of the five end-to-end seed units."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

NAMESPACE = 'deltacache-r2-independent-confirmation/20260928/v1'
DATASETS = ('cora', 'pubmed')
WORKLOADS = ('formal-uniform-owner-quartet-v2', 'formal-repeated-owner-quartet-v2',
             'formal-community-localized-quartet-v2', 'formal-degree-weighted-quartet-v1')


def seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256((NAMESPACE + '/' + label).encode()).digest()[:8], 'big')


def declared_registry() -> dict:
    units = []
    for index in range(5):
        units.append(dict(unit=index, model_seed=1 + seed(f'model/{index}') % (2**31 - 2),
            streams={dataset: {workload: seed(f'stream/{index}/{dataset}/{workload}')
                for workload in WORKLOADS} for dataset in DATASETS}))
    model_seeds = [unit['model_seed'] for unit in units]
    if len(set(model_seeds)) != 5 or set(model_seeds) & {41169, 43149, 56930}:
        raise ValueError('Reserved seeds overlap known development seeds')
    return dict(schema='r2-confirmation-seeds/v1', namespace=NAMESPACE,
        selection='SHA256 first 8 bytes big endian; model seed mapped to 1..2**31-2; no outcome search',
        datasets=list(DATASETS), workloads=list(WORKLOADS), units=units,
        deletions=64, timing_repeats=3, arms=2, expected_timings=240,
        window=4, workers=4, active_shards=20, epochs=100, query_delete_ratio=1)


def load_registry(path: Path) -> dict:
    value = json.loads(path.read_text())
    if value != declared_registry():
        raise ValueError('Registry differs from the prior outcome-independent declaration')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.out.open('x') as handle:
        json.dump(declared_registry(), handle, indent=2)
        handle.write('\n')
