"""Outcome-independent online traces: targets, queries and arrivals.

Uniform and repeated streams follow the fixed-stream owner-sampling rules at
arbitrary length. hot90 puts an exactly rounded 90% of requests on owner 0,
shuffled before node ids are chosen. A capacity failure never triggers a
different owner, a duplicated request or a seed search.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np

NAMESPACE = 'deltacache-r2-service-traces/20260929/v1'
DEVELOPMENT_SEEDS = (41169, 43149, 56930)
PARAMETER_POINTS = ((4, 4, 20), (1, 4, 20), (2, 4, 20), (8, 4, 20),
                    (4, 1, 20), (4, 2, 20), (4, 4, 10), (4, 4, 40))


def seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256((NAMESPACE + '/' + label).encode()).digest()[:8], 'big')


def targets(train_mask, assignment, *, count: int, workload: str, stream_seed: int) -> tuple[int, ...]:
    mask, owners = np.asarray(train_mask), np.asarray(assignment)
    if (mask.ndim != 1 or mask.dtype != np.bool_ or owners.shape != mask.shape
            or owners.dtype.kind not in 'iu' or isinstance(count, bool) or not isinstance(count, int)
            or count < 1 or count > int(mask.sum()) or workload not in ('uniform', 'repeated', 'hot90')):
        raise ValueError('Invalid service deletion configuration')
    eligible = np.flatnonzero(mask)
    if np.any(owners[eligible] < 0):
        raise ValueError('Active nodes must have owners')
    rng = np.random.Generator(np.random.PCG64(stream_seed))
    queues = {int(o): [int(n) for n in rng.permutation(eligible[owners[eligible] == o])]
              for o in np.unique(owners[eligible])}
    hot_flags = None
    if workload == 'hot90':
        hot_count = int(math.floor(.9 * count + .5))
        if len(queues.get(0, [])) < hot_count or sum(len(v) for k,v in queues.items() if k != 0) < count-hot_count:
            raise ValueError('Insufficient unique nodes for the declared owner-0 hot90 stream')
        hot_flags = rng.permutation([True]*hot_count + [False]*(count-hot_count))
    selected, history = [], []
    for i in range(count):
        owner = None
        if workload == 'hot90':
            if hot_flags[i]:
                owner = 0
        elif workload == 'repeated' and history and float(rng.random()) < .5:
            recent = history[-4:]
            candidate = recent[int(rng.integers(len(recent)))]
            if queues[candidate]:
                owner = candidate
        if owner is None:
            available = [o for o, nodes in queues.items() if nodes and (workload != 'hot90' or o != 0)]
            if not available:
                raise ValueError('Owner capacity exhausted')
            owner = available[int(rng.integers(len(available)))]
        selected.append(queues[owner].pop())
        history.append(owner)
    return tuple(selected)


def queries(test_nodes, *, count: int, query_seed: int) -> tuple:
    nodes = np.asarray(test_nodes)
    if (nodes.ndim != 1 or nodes.dtype.kind not in 'iu' or len(nodes) < 32
            or np.any(nodes < 0) or len(np.unique(nodes)) != len(nodes) or count < 1):
        raise ValueError('Need at least 32 distinct retained query nodes')
    rng = np.random.Generator(np.random.PCG64(query_seed))
    return tuple((tuple(int(n) for n in rng.choice(np.sort(nodes), 32, replace=False)),) for _ in range(count))


def arrivals(*, count: int, rate: float, pattern: str, arrival_seed: int, burst_size: int = 8) -> tuple[int, ...]:
    if (isinstance(count, bool) or not isinstance(count, int) or count < 1
            or isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0
            or pattern not in ('poisson', 'burst') or isinstance(burst_size, bool)
            or not isinstance(burst_size, int) or burst_size < 1):
        raise ValueError('Invalid exogenous arrival configuration')
    rng = np.random.Generator(np.random.PCG64(arrival_seed))
    if pattern == 'poisson':
        seconds = np.cumsum(rng.exponential(1/rate, size=count))
    else:
        # Fixed bursts and exponential inter-burst gaps give the same expected
        # long-run request rate. Realized finite-episode rates are reported.
        groups = (count + burst_size - 1)//burst_size
        seconds = np.repeat(np.cumsum(rng.exponential(burst_size/rate, size=groups)), burst_size)[:count]
    ns = [int(round(float(value) * 1e9)) for value in seconds]
    if max(ns) > 2**63-1:
        raise ValueError('Arrival horizon exceeds int64')
    return tuple(ns)


def trace_seeds(dataset: str, model_seed: int, workload: str, episode: int) -> dict:
    # No W/P/S, arm or measured throughput enters a seed. Across a parameter
    # comparison the same random draws are reused where the populations agree.
    label = f'{dataset}/{model_seed}/{workload}/episode{episode}'
    return {key: seed(label+'/'+key) for key in ('targets', 'queries', 'arrivals')}


def registry() -> dict:
    return dict(schema='r2-service-protocol/v1', namespace=NAMESPACE,
        parameter_points=[dict(window=w, workers=p, shards=s) for w,p,s in PARAMETER_POINTS],
        development_seeds=list(DEVELOPMENT_SEEDS),
        online_pilot=dict(dataset='pubmed', model_seed=41169, episode=0, deletions=256,
            workloads=['uniform','hot90'], patterns=['poisson','burst'], load_ratios=[.25,.8,1.1],
            window=4, workers=4, shards=20, expected_cells=12),
        online_representatives=[dict(label='low_uniform',workload='uniform',pattern='poisson',load_ratio=.25),
            dict(label='near_hot_burst',workload='hot90',pattern='burst',load_ratio=.8),
            dict(label='overload_hot_burst',workload='hot90',pattern='burst',load_ratio=1.1)],
        representative_episodes=list(range(1,6)), representative_deletions=512,
        representative_windows=[2,4,8], burst_size=8,
        arrival_policy='Infinite FIFO; no drop/backpressure; admit only arrived requests; no fill wait',
        seed_rule='SHA256 namespace/label first 8 bytes, big endian; no outcome search')
