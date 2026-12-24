#!/usr/bin/env python3
"""Validation-key study on the group-aggregation backend: same candidates, four key designs."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from deltacache.execution import runner_common as common
from deltacache.backends.group_aggregation import ALGORITHM, POLICIES, AggregationBackend, fingerprint, scenarios
from deltacache.execution.dependency_sizes import projection_sizes
from deltacache.core.canonical import probability_output_sha256
from deltacache.state.metrics import compare_outputs

np = common.np


def observation(state, output, queries):
    return dict(state=fingerprint(state), output=probability_output_sha256(output.probabilities),
        query=probability_output_sha256(np.ascontiguousarray(output.probabilities[queries])),
        weights=state.weights.tolist(), step=state.base.step)


def errors(actual, expected, actual_state, expected_state, queries):
    metrics = asdict(compare_outputs(actual, expected))
    actual_fingerprint, expected_fingerprint = fingerprint(actual_state), fingerprint(expected_state)
    metrics.update(observed_state=actual_fingerprint, expected_state=expected_fingerprint,
        observed_output=probability_output_sha256(actual.probabilities),
        expected_output=probability_output_sha256(expected.probabilities),
        observed_query=probability_output_sha256(np.ascontiguousarray(actual.probabilities[queries])),
        expected_query=probability_output_sha256(np.ascontiguousarray(expected.probabilities[queries])),
        state_match=actual_fingerprint == expected_fingerprint,
        output_match=actual.probabilities.tobytes() == expected.probabilities.tobytes(),
        query_match=actual.probabilities[queries].tobytes() == expected.probabilities[queries].tobytes(),
        probability_max_abs=float(np.max(np.abs(actual.probabilities-expected.probabilities))),
        weights_max_abs=float((actual_state.weights-expected_state.weights).abs().max()))
    return metrics


def run_case(backend, initial, requests, queries, out, *, window, validation_repeats):
    out.mkdir()
    common.dump(out/'schedule.json', dict(requests=[asdict(r) for r in requests],
        query_nodes=queries.tolist(), window=window, initial_sample=list(initial.sample_ids),
        owners=[backend.plain.owner_shard(initial.base, r.target_node) for r in requests],
        triggers=[backend.refits(initial, r) for r in requests]))
    gold_states, gold_outputs, gold_rows = [initial], [], []
    for request in requests:
        (state, output), ns = common.timed(backend, lambda: backend.fresh(gold_states[-1], request))
        gold_states.append(state)
        gold_outputs.append(output)
        gold_rows.append(dict(**observation(state, output, queries), fresh_ns=ns))
    common.dump(out/'oracle.json', gold_rows)
    np.savez_compressed(out/'oracle_probabilities.npz',
        probabilities=np.stack([o.probabilities for o in gold_outputs]),
        eval_mask=gold_outputs[0].eval_mask, labels=initial.base.data.y.numpy(), query_nodes=queries)

    # Diagnostic candidates include planner-declined requests. They do not
    # count as constructed work of the first-owner runtime below.
    diagnostic, comparisons, costs, omissions, candidate_outputs = [], [], [], [], []
    for start in range(0, len(requests), window):
        batch = requests[start:start+window]
        built = {}
        seen = set()
        admitted = {}
        for request in batch:
            owner = backend.plain.owner_shard(initial.base, request.target_node)
            admitted[request.step] = owner not in seen
            seen.add(owner)
            candidate, ns = common.timed(backend, lambda r=request:
                                         backend.build(gold_states[start], r))
            projection=projection_sizes(backend,gold_states[start],request)
            if set(projection['fields'])!=dict(candidate.signature).keys():
                raise RuntimeError('Dependency size accounting differs from actual signature fields')
            built[request.step] = candidate
            diagnostic.append(dict(step=request.step, planner_admitted=admitted[request.step],
                build_ns=ns, metadata=candidate.metadata(),
                metadata_bytes=len(json.dumps(candidate.metadata(), sort_keys=True).encode()),
                model_bytes=len(candidate.model_payload), weights_bytes=len(candidate.weights_payload or b''),
                model_sha256=hashlib.sha256(candidate.model_payload).hexdigest(), sha256=candidate.sha256,
                dependency_sizes=projection))
        for request in batch:
            i = request.step
            current, candidate = gold_states[i], built[i]
            (actual_state, actual_output), apply_ns = common.timed(backend,
                lambda: backend.apply(current, request, candidate))
            candidate_outputs.append(actual_output.probabilities)
            error = errors(actual_output, gold_outputs[i], actual_state, gold_states[i+1], queries)
            current_reads = backend.read_set(current, request)
            changed = [key for key, value in candidate.signature
                       if current_reads.get(key) != value]
            semantic_match = all(error[key] for key in ('state_match', 'output_match', 'query_match'))
            for policy in POLICIES:
                accepted = None
                for repeat in range(validation_repeats):
                    decision, ns = common.timed(backend,
                        lambda: backend.validate(current, request, candidate, policy))
                    if accepted is not None and accepted != decision:
                        raise RuntimeError('Validator decision changed during unchanged replay')
                    accepted = decision
                    costs.append(dict(step=i, policy=policy, repeat=repeat, validation_ns=ns))
                comparisons.append(dict(step=i, policy=policy, accepted=accepted,
                    planner_admitted=admitted[i], false_accept=accepted and not semantic_match,
                    conservative_reject=not accepted and semantic_match,
                    changed_dependencies=';'.join(changed), unchecked_apply_ns=apply_ns, **error))
                if policy in ('full_signature', 'version_vector') and accepted and not semantic_match:
                    raise RuntimeError(f'Complete dependency policy falsely accepted {policy}:{i}')
            # Omit actual changed cross-model reads only; this deliberately
            # invalid policy is a dependency-audit negative control.
            removed = tuple(key for key in changed if key.startswith('aggregation.model.'))
            if removed:
                decision = backend.validate(current, request, candidate, 'full_signature', omit=removed)
                omissions.append(dict(step=i, omitted=list(removed), accepted=decision,
                    false_accept=decision and not semantic_match, **error))
    common.dump(out/'candidate_records.json', diagnostic)
    np.savez_compressed(out/'matched_candidate_probabilities.npz',
                        probabilities=np.stack(candidate_outputs))
    common.write_csv(out/'matched_decisions.csv', comparisons)
    common.write_csv(out/'validation_costs.csv', costs)
    common.dump(out/'omission_negative_controls.json', omissions)

    runtime = []
    for policy in POLICIES:
        state, policy_rows = initial, []
        constructed_ns = 0
        for start in range(0, len(requests), window):
            batch = requests[start:start+window]
            seen, candidates, build_costs = set(), {}, {}
            for request in batch:
                owner = backend.plain.owner_shard(state.base, request.target_node)
                if owner not in seen:
                    candidate, ns = common.timed(backend, lambda r=request: backend.build(state, r))
                    candidates[request.step] = candidate
                    build_costs[request.step] = ns
                    constructed_ns += ns
                seen.add(owner)
            for request in batch:
                i = request.step
                if i not in candidates:
                    (state, output), ns = common.timed(backend, lambda: backend.fresh(state, request))
                    accepted, route = None, 'FRESH_PLANNER_DECLINE'
                else:
                    (state, output, accepted), ns = common.timed(backend,
                        lambda: backend.route(state, request, candidates[i], policy))
                    route = 'REUSE' if accepted else 'FRESH_INVALID'
                error = errors(output, gold_outputs[i], state, gold_states[i+1], queries)
                if policy != 'owner_counter' and not all(error[k] for k in
                                                       ('state_match', 'output_match', 'query_match')):
                    raise RuntimeError(f'Safe-policy trajectory mismatch {policy}:{i}')
                policy_rows.append(dict(step=i, policy=policy, route=route,
                    accepted=accepted, route_ns=ns,candidate_build_ns=build_costs.get(i,0), **error))
        runtime.extend(policy_rows)
        common.write_csv(out/'runtime.csv', runtime)
        common.dump(out/f'{policy}_runtime_summary.json', dict(
            constructed=sum(row['route'] != 'FRESH_PLANNER_DECLINE' for row in policy_rows),
            construction_ns=constructed_ns, route_ns=sum(row['route_ns'] for row in policy_rows),
            invalid_fallback=sum(row['route'] == 'FRESH_INVALID' for row in policy_rows),
            invalidated_construction_ns=sum(row['candidate_build_ns'] for row in policy_rows if row['route']=='FRESH_INVALID'),
            unused_candidates=0,cancelled_candidates=0,
            realized_reuse=sum(row['route'] == 'REUSE' for row in policy_rows),
            mismatched_prefixes=sum(not all(row[k] for k in ('state_match','output_match','query_match'))
                                    for row in policy_rows),
            scope='sequential mechanism service; no four-GPU performance claim'))
        print(json.dumps(dict(case=out.name, completed_policy=policy,
            invalid_fallback=sum(row['route']=='FRESH_INVALID' for row in policy_rows),
            mismatches=sum(not row['state_match'] for row in policy_rows))), flush=True)
    return dict(matched_rows=len(comparisons), runtime_rows=len(runtime),
        owner_false_accepts=sum(r['false_accept'] for r in comparisons if r['policy']=='owner_counter'),
        full_runtime_fallbacks=sum(r['route']=='FRESH_INVALID' for r in runtime if r['policy']=='full_signature'),
        omission_false_accepts=sum(r['false_accept'] for r in omissions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('cora','pubmed','synthetic_smoke'), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-seed', type=int, default=41169)
    parser.add_argument('--deletions', type=int, choices=(8,16), default=8)
    parser.add_argument('--group-size', type=int, default=20)
    parser.add_argument('--window', type=int, choices=(2,4), default=4)
    parser.add_argument('--validation-repeats', type=int, default=10)
    args = parser.parse_args()
    if args.validation_repeats < 1:
        raise ValueError('Positive validation repeat count required')
    args.out.mkdir(parents=True, exist_ok=False)
    state = dict(status='RUNNING', completed_cases=[])
    common.dump(args.out/'status.json', state)
    try:
        common.torch.set_num_threads(4)
        loaded = common.load_dataset(args.dataset, args.data_root, split_seed=2024)
        smoke = args.dataset == 'synthetic_smoke'
        if not smoke and loaded.manifest['dataset_tensor_sha256'] != common.EXPECTED_DATA[args.dataset]:
            raise ValueError('Dataset content differs from the evaluated version')
        config = common.BackendConfig(dataset=args.dataset, data_root=args.data_root,
            stream_id=f'agg-{args.dataset}', seed=args.model_seed, device='cuda:0',
            num_shards=4 if smoke else 20, shard_epochs=3 if smoke else 100,
            hidden_channels=8 if smoke else 64)
        plain = common.PlainGraphEraserAdapter(config, loaded.data)
        parent, parent_ns = common.timed(plain, plain.initial_state)
        backend = AggregationBackend(plain, group_size=min(args.group_size, plain.active_shard_count))
        initial, aggregation_parent_ns = common.timed(backend, lambda: backend.initial_state(parent))
        # Keep the exact scenario selection across the group-size boundary scan.
        design = AggregationBackend(plain, group_size=plain.active_shard_count)
        traces = scenarios(initial, design, deletions=args.deletions)
        queries = parent.data.test_mask.nonzero(as_tuple=True)[0][:32].numpy()
        if len(queries) != 32:
            raise ValueError('Need 32 retained test nodes')
        common.dump(args.out/'config.json', dict(settings={**asdict(config), 'data_root':str(args.data_root)},
            dataset_manifest=loaded.manifest, algorithm=ALGORITHM, config_id=backend.config_id,
            group_size=backend.group_size, sample_seed=backend.sample_seed,
            sample_ids=initial.sample_ids, parent_id=initial.parent_id,
            parent_ns=parent_ns, aggregation_parent_ns=aggregation_parent_ns,
            validation_repeats=args.validation_repeats, deletions=args.deletions, window=args.window,
            scope='explicit experimental aggregation backend; separate from original native D3'))
        summaries = {}
        for name, requests in traces.items():
            state['active_case'] = name
            common.dump(args.out/'status.json', state)
            summaries[name] = run_case(backend, initial, requests, queries, args.out/name,
                                      window=args.window, validation_repeats=args.validation_repeats)
            state['completed_cases'].append(name)
            common.dump(args.out/'status.json', state)
        common.dump(args.out/'summary.json', summaries)
        state.update(status='COMPLETE', active_case=None)
    except BaseException as error:
        state.update(status='FAILED', error=repr(error))
        raise
    finally:
        common.dump(args.out/'status.json', state)


if __name__ == '__main__':
    main()
