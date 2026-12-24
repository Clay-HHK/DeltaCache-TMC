#!/usr/bin/env python3
"""Fault injection on DeltaCache builds and prediction entries (CPU, synthetic graph).

Expected behaviour per class:
  h_*  resealed header field change (owner read set)       -> rejected, recomputed, equal to reference
  r_*  resealed change of a field the owner key ignores    -> accepted, equal to reference
  i_*  integrity faults (byte flips, malformed payload)    -> fail-stop
  p_*  prediction-entry value faults                       -> fail-stop; p_swap -> recomputed, equal
Diagnostic only: p_flip_unchecked repeats p_flip with verification bypassed and
records whether the corruption would have reached the served output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import deltacache_coordinator
from deltacache.execution.withdrawal import WithdrawalColdPrefix
from deltacache.core import cold_prefix as cp
from deltacache.core import prediction_reuse
from deltacache.core.canonical import canonical_json_bytes

common, pilot = native.common, native.pilot
SEEDS = (41169, 43149, 56930)
HEADER_FIELDS = ('owner_version', 'owner_history', 'edge_index', 'train_mask', 'x', 'target', 'config', 'partition', 'seed')
CLASSES = tuple(f'h_{f}' for f in HEADER_FIELDS) + ('r_step', 'r_deleted_prefix', 'i_payload_flip', 'i_header_flip',
                                                    'i_payload_truncated', 'p_flip', 'p_zero', 'p_swap')


def flip_hex(text: str) -> str:
    return ('0' if text[0] != '0' else '1') + text[1:]


def reseal(header: bytes, payload: bytes) -> cp.ColdPrefixCandidate:
    return cp.ColdPrefixCandidate(header, payload, hashlib.sha256(header + payload).hexdigest())


def tamper(kind: str, candidate, backend, view, request):
    h = json.loads(candidate.header)
    if kind.startswith(('h_', 'r_')):
        field = kind[2:]
        if field == 'owner_version':
            h['owner_version'] += 1
        elif field == 'owner_history':
            h['owner_history'] = flip_hex(h['owner_history'])
        elif field in ('edge_index', 'train_mask', 'x'):
            h['training_input'][field] = flip_hex(h['training_input'][field])
        elif field == 'target':
            owner = backend.owner_shard(view, request.target_node)
            mask = (view.shard_assignment == owner) & view.data.train_mask
            other = [int(n) for n in mask.nonzero(as_tuple=True)[0] if int(n) != request.target_node
                     and int(n) not in view.deleted_nodes]
            h['target'] = other[0]
        elif field == 'config':
            h['config'] = flip_hex(h['config'])
        elif field == 'partition':
            h['context']['partition_digest'] = flip_hex(h['context']['partition_digest'])
        elif field == 'seed':
            h['seed'] += 1
        elif field == 'step':
            h['step'] += 5
        elif field == 'deleted_prefix':
            h['deleted_prefix'] = sorted(h['deleted_prefix'] + [10 ** 6])
        return reseal(canonical_json_bytes(h), candidate.model_payload)
    payload, header = bytearray(candidate.model_payload), bytearray(candidate.header)
    if kind == 'i_payload_flip':
        payload[len(payload) // 2] ^= 0xFF
        return cp.ColdPrefixCandidate(candidate.header, bytes(payload), candidate.sha256)
    if kind == 'i_header_flip':
        header[len(header) // 2] ^= 0x01
        return cp.ColdPrefixCandidate(bytes(header), candidate.model_payload, candidate.sha256)
    if kind == 'i_payload_truncated':
        return reseal(candidate.header, bytes(payload[:len(payload) // 2]))
    raise ValueError(kind)


def pick_requests(parent, backend, trial: int) -> tuple:
    """Four consecutive deletions of distinct train nodes, rotated per trial."""
    train = [int(n) for n in parent.data.train_mask.nonzero(as_tuple=True)[0]]
    chosen = [train[(trial * 7 + 13 * k) % len(train)] for k in range(4)]
    if len(set(chosen)) != 4:
        chosen = train[trial % len(train):][:4]
    return tuple(pilot.DeletionRequest(f'm8:{trial}:{i}', i, t) for i, t in enumerate(chosen))


def candidate_trial(kind, backend, service, parent, requests):
    state = service.initial_state(backend.clone_state(parent), dataset_sha256=parent.data._e1_dataset_sha256)
    views = service.prepare_prefix_batch(state, requests)
    built = service.build_prefix_candidate(state, views[0], requests[0])
    faulty = tamper(kind, built, backend, views[0], requests[0])
    gold = backend.fresh_unlearn(backend.clone_state(parent), requests[0])
    try:
        check, routed = service.route_prefix_candidate(state, requests[0], faulty)
    except cp.D3ProtocolError as error:
        return 'protocol_error', str(error)
    exact = (routed.output.probabilities.tobytes() == gold.output.probabilities.tobytes()
             and common.backend_state_fingerprint(service.logical_state_view(routed.next_state))
             == common.backend_state_fingerprint(gold.next_state))
    route = routed.route.value
    return f'{route.lower()}_{"exact" if exact else "DIFFERS"}', check.verdict.value


def cache_trial(kind, backend, parent, verify=True):
    backend.reset_prediction_cache()
    deltacache_coordinator.install(backend, backend)
    cache = backend._owner_prediction_cache
    view = backend.clone_state(parent)
    reference = backend.ensemble_output(view).probabilities.tobytes()
    if kind in ('p_flip', 'p_zero'):
        key, value, checksum = cache.entries[0]
        if kind == 'p_flip':
            value.view(-1)[value.numel() // 2] += 1e-3
        else:
            value.zero_()
    elif kind == 'p_swap':
        cache.entries[0], cache.entries[1] = cache.entries[1], cache.entries[0]
    if not verify:
        original = cache._load
        cache._load = lambda owner: cache.entries[owner][1]
    try:
        served = backend.ensemble_output(view).probabilities.tobytes()
    except cp.D3ProtocolError as error:
        return 'protocol_error', str(error)
    finally:
        if not verify:
            cache._load = original
    return ('served_exact' if served == reference else 'served_DIFFERS'), f'evaluations={cache.model_evaluations}'


EXPECTED = {**{f'h_{f}': 'fresh_invalid_exact' for f in HEADER_FIELDS}, 'r_step': 'candidate_exact',
            'r_deleted_prefix': 'candidate_exact', 'i_payload_flip': 'protocol_error', 'i_header_flip': 'protocol_error',
            'i_payload_truncated': 'protocol_error', 'p_flip': 'protocol_error', 'p_zero': 'protocol_error',
            'p_swap': 'served_exact'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    common.torch.set_num_threads(4)
    loaded = common.load_dataset('synthetic_smoke', 'unused', split_seed=2024)
    rows, started = [], time.perf_counter()
    for seed in SEEDS:
        cfg = common.BackendConfig(dataset='synthetic_smoke', data_root='unused', stream_id=f'm8-{seed}', seed=seed,
                                     device='cpu', num_shards=4, shard_epochs=2, hidden_channels=8)
        backend = common.PlainGraphEraserAdapter(cfg, loaded.data)
        cached = common.PlainGraphEraserAdapter(replace(cfg, reuse_owner_predictions=True), loaded.data)
        parent = backend.initial_state()
        kind_cls = deltacache_coordinator.deltacache_service_class(WithdrawalColdPrefix)
        service = kind_cls(backend, auto_publish_query_cache=False, reuse_commit_view=True, validator='owner_scope')
        for trial in range(args.trials):
            requests = pick_requests(parent, backend, trial)
            for kind in CLASSES:
                if kind.startswith('p_'):
                    outcome, detail = cache_trial(kind, cached, parent)
                else:
                    outcome, detail = candidate_trial(kind, backend, service, parent, requests)
                rows.append(dict(seed=seed, trial=trial, fault_class=kind, outcome=outcome, expected=EXPECTED[kind],
                                 ok=outcome == EXPECTED[kind], detail=detail[:160]))
            outcome, detail = cache_trial('p_flip', cached, parent, verify=False)
            rows.append(dict(seed=seed, trial=trial, fault_class='p_flip_unchecked', outcome=outcome,
                             expected='diagnostic', ok='', detail=detail))
    with (args.out / 'trials.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for kind in CLASSES + ('p_flip_unchecked',):
        items = [r for r in rows if r['fault_class'] == kind]
        violations = sum(1 for r in items if r['ok'] is False)
        outcomes = {}
        for r in items:
            outcomes[r['outcome']] = outcomes.get(r['outcome'], 0) + 1
        summary.append(dict(fault_class=kind, trials=len(items), expected=items[0]['expected'],
                            violations=violations if kind != 'p_flip_unchecked' else '',
                            upper_bound_95=(min(1.0, 3 / len(items)) if violations == 0 else '') if kind != 'p_flip_unchecked' else '',
                            outcomes=json.dumps(outcomes, sort_keys=True)))
    with (args.out / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    total = sum(1 for r in rows if r['fault_class'] != 'p_flip_unchecked')
    bad = sum(1 for r in rows if r['ok'] is False)
    (args.out / 'verification.json').write_text(json.dumps(dict(
        trials=total, violations=bad, pooled_upper_bound_95=min(1.0, 3 / total) if bad == 0 else None,
        classes=len(CLASSES), seeds=SEEDS, trials_per_seed=args.trials, seconds=time.perf_counter() - started,
        scope='deltacache runtime on CPU, synthetic graph; candidate faults via the public ColdPrefixCandidate, cache faults via '
              'owner prediction-cache entries'), indent=2) + '\n')
    for s in summary:
        print(s)


if __name__ == '__main__':
    main()
