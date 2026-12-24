"""Aggregation backend whose deletions read other owners' models.

A deletion retrains its owner from scratch and, if the deleted node belongs to
the fixed aggregation sample, refits the weights of the owner's group from the
retained samples and the current partition models. Used only by the validation
key study. Version vectors assume immutable parent inputs and that every state
change passes through the transition contract.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass, replace

from deltacache.execution import runner_common as common
from deltacache.core.canonical import (
    canonical_json_bytes, decode_base_models, encode_base_models, model_fingerprint)
from deltacache.core.cold_prefix import tensor_digest, training_config_digest
from deltacache.state.backends.graphrevoker_core import (
    collect_model_posteriors, deterministic_optimal_sample, fit_optimal_weights)
from deltacache.state.backends.grapheraser import advance_shard_history
from deltacache.state.graph_ops import delete_node, flatten_parameters
from deltacache.state.outputs import PredictionOutput

torch, np = common.torch, common.np
POLICIES = ('owner_counter', 'global_version', 'version_vector', 'full_signature')
ALGORITHM = 'research-mutable-aggregation/v1'


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True)
class AggregationState:
    base: object
    weights: torch.Tensor
    sample_ids: tuple[int, ...]
    parent_id: str


def fingerprint(state: AggregationState) -> str:
    data = state.base.data
    return digest(dict(base=common.backend_state_fingerprint(state.base),
        x=tensor_digest(data.x), y=tensor_digest(data.y),
        deleted_mask=tensor_digest(getattr(data, 'deleted_mask',
            torch.zeros(int(data.num_nodes), dtype=torch.bool))),
        val_mask=tensor_digest(data.val_mask), weights=tensor_digest(state.weights),
        sample_ids=state.sample_ids, parent_id=state.parent_id))


@dataclass(frozen=True)
class AggregationCandidate:
    request_id: str
    step: int
    target: int
    owner: int
    parent_id: str
    config_id: str
    global_step: int
    owner_version: int
    version_vector: tuple[tuple[int, int], ...]
    signature: tuple[tuple[str, str], ...]
    model_payload: bytes
    weights_payload: bytes | None
    sha256: str = ''

    def metadata(self) -> dict:
        fields = asdict(self)
        for name in ('model_payload', 'weights_payload', 'sha256'):
            fields.pop(name)
        return fields

    def payload_digest(self) -> str:
        metadata = canonical_json_bytes(self.metadata())
        return hashlib.sha256(metadata + len(self.model_payload).to_bytes(8, 'big') +
            self.model_payload + (self.weights_payload or b'')).hexdigest()


class AggregationBackend:
    def __init__(self, plain: object, *, group_size: int = 20,
                 sample_seed: int = 291307, weight_epochs: int = 20) -> None:
        if not 1 <= group_size <= plain.active_shard_count or weight_epochs < 1:
            raise ValueError('Invalid aggregation scope or optimization count')
        self.plain, self.device = plain, plain.device
        self.group_size, self.sample_seed, self.weight_epochs = group_size, sample_seed, weight_epochs
        self.groups = tuple(tuple(range(i, min(i+group_size, plain.active_shard_count)))
            for i in range(0, plain.active_shard_count, group_size))
        self.config_id = digest(dict(algorithm=ALGORITHM, training=training_config_digest(plain),
            group_size=group_size, sample_seed=sample_seed, weight_epochs=weight_epochs,
            sample_rule='min(max(1,floor(0.1*ntrain)),1000)', weight_lr=0.001,
            aggregation_graph='induced retained sample', group_mix='equal groups'))
        self.service = common.GraphAwareDeltaCache(plain, auto_publish_query_cache=False)

    def group(self, owner: int) -> tuple[int, ...]:
        return self.groups[owner // self.group_size]

    def initial_state(self, parent: object) -> AggregationState:
        limit = min(max(1, int(parent.data.train_mask.sum())//10), 1000)
        ids = tuple(deterministic_optimal_sample(parent.data.train_mask,
                    sample_limit=limit, seed=self.sample_seed).tolist())
        weights = torch.zeros(self.plain.active_shard_count, dtype=torch.float32)
        provisional = AggregationState(parent, weights, ids, '')
        for group in self.groups:
            weights[list(group)] = self._fit(provisional, group)
        parent_id = digest(dict(config=self.config_id, base=common.backend_state_fingerprint(parent),
            x=tensor_digest(parent.data.x), y=tensor_digest(parent.data.y), sample=ids,
            weights=tensor_digest(weights)))
        return replace(provisional, parent_id=parent_id)

    def _sample(self, state: AggregationState, group: tuple[int, ...]) -> torch.Tensor:
        ids = torch.tensor(state.sample_ids, dtype=torch.int64)
        if not len(ids):
            return ids
        assignment = state.base.shard_assignment[ids]
        keep = state.base.data.train_mask[ids] & torch.tensor(
            [int(owner) in group for owner in assignment], dtype=torch.bool)
        return ids[keep]

    def _fit(self, state: AggregationState, group: tuple[int, ...]) -> torch.Tensor:
        ids = self._sample(state, group)
        if not len(ids) or len(group) == 1:
            return torch.full((len(group),), 1/len(group), dtype=torch.float32)
        posteriors = collect_model_posteriors(
            [state.base.shard_models[i] for i in group], state.base.data,
            device=self.device, node_ids=ids)
        return fit_optimal_weights(posteriors, state.base.data.y[ids],
                                   epochs=self.weight_epochs, learning_rate=0.001)

    def _check(self, state: AggregationState, request: object, *, commit: bool) -> int:
        if ((commit and request.step != state.base.step) or request.step < state.base.step
                or not 0 <= request.target_node < int(state.base.data.num_nodes)
                or not bool(state.base.data.train_mask[request.target_node])
                or request.target_node in state.base.deleted_nodes):
            raise ValueError('Request is not an active ordered training-node deletion')
        return self.plain.owner_shard(state.base, request.target_node)

    def refits(self, state: AggregationState, request: object) -> bool:
        return request.target_node in state.sample_ids

    def read_set(self, state: AggregationState, request: object) -> dict[str, str]:
        owner = self._check(state, request, commit=False)
        data = delete_node(state.base.data, request.target_node)
        local = common.exact_shard_data(data, state.base.shard_assignment, owner)
        result = {f'train.{name}': tensor_digest(getattr(local, name))
                  for name in ('x', 'y', 'edge_index', 'train_mask')}
        result['train.seed'] = digest((state.base.seed, self.plain.initial_seed_namespace, owner))
        result['refit'] = digest(self.refits(state, request))
        if self.refits(state, request):
            after = replace(state, base=replace(state.base, data=data))
            group = self.group(owner)
            ids = self._sample(after, group)
            result['aggregation.sample'] = tensor_digest(ids)
            if len(ids) and len(group) > 1:
                selected = torch.zeros(int(data.num_nodes), dtype=torch.bool)
                selected[ids] = True
                edges = data.edge_index[:, selected[data.edge_index[0]] & selected[data.edge_index[1]]]
                result.update({'aggregation.x': tensor_digest(data.x[ids]),
                    'aggregation.y': tensor_digest(data.y[ids]),
                    'aggregation.edges': tensor_digest(edges)})
                for i in group:
                    # The target model is freshly constructed from train.*.
                    if i != owner:
                        result[f'aggregation.model.{i}'] = model_fingerprint(state.base.shard_models[i])
        return result

    def versions(self, state: AggregationState, request: object) -> tuple:
        owner = self.plain.owner_shard(state.base, request.target_node)
        dependencies = self.group(owner) if self.refits(state, request) else (owner,)
        return tuple((i, state.base.shard_versions[i]) for i in dependencies)

    def build(self, state: AggregationState, request: object) -> AggregationCandidate:
        owner = self._check(state, request, commit=False)
        reads = self.read_set(state, request)
        _, model, _ = self.plain.retrain_owner(state.base, request)
        updated = self.service._logical_successor(state.base,
            replace(request, step=state.base.step), owner, model)
        weights = None
        if self.refits(state, request):
            weights = self._fit(replace(state, base=updated), self.group(owner)).numpy().tobytes()
        candidate = AggregationCandidate(request.request_id, request.step, request.target_node,
            owner, state.parent_id, self.config_id, state.base.step,
            state.base.shard_versions[owner], self.versions(state, request),
            tuple(sorted(reads.items())), encode_base_models((model.cpu(),)), weights)
        return replace(candidate, sha256=candidate.payload_digest())

    def _integrity(self, state: AggregationState, request: object,
                   candidate: AggregationCandidate) -> int:
        owner = self._check(state, request, commit=True)
        if (not isinstance(candidate, AggregationCandidate)
                or candidate.sha256 != candidate.payload_digest()
                or (candidate.request_id, candidate.step, candidate.target, candidate.owner,
                    candidate.parent_id, candidate.config_id) !=
                   (request.request_id, request.step, request.target_node, owner,
                    state.parent_id, self.config_id)):
            raise ValueError('Candidate integrity, origin or request binding differs')
        return owner

    def validate(self, state: AggregationState, request: object, candidate: AggregationCandidate,
                 policy: str, *, omit: tuple[str, ...] = ()) -> bool:
        owner = self._integrity(state, request, candidate)
        if policy == 'owner_counter':
            return candidate.owner_version == state.base.shard_versions[owner]
        if policy == 'global_version':
            return candidate.global_step == state.base.step
        if policy == 'version_vector':
            return candidate.version_vector == self.versions(state, request)
        if policy == 'full_signature':
            current = self.read_set(state, request)
            built = dict(candidate.signature)
            for field in omit:
                current.pop(field, None)
                built.pop(field, None)
            return current == built
        raise ValueError('Unknown policy')

    def apply(self, state: AggregationState, request: object,
              candidate: AggregationCandidate) -> tuple:
        """Apply after validation, or explicitly unchecked for oracle diagnostics."""
        owner = self._integrity(state, request, candidate)
        model, = decode_base_models(candidate.model_payload, (state.base.shard_models[owner],))
        base = self.service._logical_successor(state.base, request, owner, model)
        weights = state.weights.clone()
        if candidate.weights_payload is not None:
            group = self.group(owner)
            values = np.frombuffer(candidate.weights_payload, dtype=np.float32).copy()
            if len(values) != len(group) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Malformed aggregation payload')
            weights[list(group)] = torch.from_numpy(values)
        actual = replace(state, base=base, weights=weights)
        return actual, self.output(actual)

    def fresh(self, state: AggregationState, request: object) -> tuple:
        owner = self._check(state, request, commit=True)
        _, model, data = self.plain.retrain_owner(state.base, request)
        # Independent state assembly, without candidate decode/apply/successor.
        current = state.base
        models, versions = list(current.shard_models), list(current.shard_versions)
        models[owner], versions[owner] = model.cpu(), versions[owner]+1
        history, sequence = advance_shard_history(current, owner, request.target_node)
        base = replace(current, data=data.cpu(), shard_models=tuple(models),
            shard_assignment=current.shard_assignment.clone(), shard_versions=tuple(versions),
            step=current.step+1, graph_version=current.graph_version+1,
            model_version=current.model_version+1,
            deleted_nodes=tuple(sorted((*current.deleted_nodes, request.target_node))),
            shard_history_digests=history, shard_local_sequences=sequence)
        actual = replace(state, base=base, weights=state.weights.clone())
        if self.refits(state, request):
            group = self.group(owner)
            actual.weights[list(group)] = self._fit(actual, group)
        return actual, self.output(actual)

    def route(self, state: AggregationState, request: object,
              candidate: AggregationCandidate, policy: str) -> tuple:
        accepted = self.validate(state, request, candidate, policy)
        updated, output = self.apply(state, request, candidate) if accepted else self.fresh(state, request)
        return updated, output, accepted

    def output(self, state: AggregationState) -> PredictionOutput:
        data = state.base.data
        features = data.x.to(self.device)
        assignment, edges = state.base.shard_assignment, data.edge_index
        probabilities = torch.zeros((int(data.num_nodes), int(data.y.max())+1), device=self.device)
        for owner in range(self.plain.active_shard_count):
            allowed = (assignment == owner) | data.test_mask
            subedges = edges[:, allowed[edges[0]] & allowed[edges[1]]].to(self.device)
            with torch.no_grad():
                prediction = self.plain._functional_model_output(
                    state.base.shard_models[owner], features, subedges)
                probabilities += state.weights[owner].to(self.device) * torch.softmax(prediction, dim=1)
        probabilities /= len(self.groups)
        probabilities = probabilities.cpu().numpy()
        mask = data.test_mask.numpy()
        accuracy = float(np.mean(probabilities[mask].argmax(axis=1) == data.y.numpy()[mask]))
        parameters = torch.cat([flatten_parameters(m) for m in
            state.base.shard_models[:self.plain.active_shard_count]] + [state.weights]).numpy()
        return PredictionOutput(probabilities, parameters, mask, accuracy)


def scenarios(state: AggregationState, backend: AggregationBackend, *, deletions: int) -> dict:
    """Outcome-independent owner/sample/id selection fixed before execution."""
    if deletions not in (8, 16):
        raise ValueError('Mechanism protocol requires 8 or 16 distinct deletions')
    sample = set(state.sample_ids)
    available = {}
    for owner in range(backend.plain.active_shard_count):
        nodes = ((state.base.shard_assignment == owner) & state.base.data.train_mask).nonzero(as_tuple=True)[0].tolist()
        available[owner] = {True: [n for n in nodes if n in sample],
                            False: [n for n in nodes if n not in sample]}
    per_owner = deletions//2
    group = next((g for g in backend.groups if len(g) >= 2 and
        sum(len(available[i][True]) >= per_owner and len(available[i][False]) >= per_owner for i in g) >= 2), None)
    if group is None:
        raise ValueError('Fixed sample has insufficient two-owner capacity; do not resample')
    a, b = [i for i in group if len(available[i][True]) >= per_owner and
            len(available[i][False]) >= per_owner][:2]
    definitions = {
        'unrelated': [(a, False), (b, False)] * per_owner,
        'cross_owner': [(a, False), (b, True)] * per_owner,
        'same_owner': [(a, False), (a, True), (b, False), (b, True)] * (deletions//4),
    }
    result = {}
    for name, pattern in definitions.items():
        counts, requests = {}, []
        for step, key in enumerate(pattern):
            index = counts.get(key, 0)
            target = available[key[0]][key[1]][index]
            counts[key] = index+1
            requests.append(common.DeletionRequest(f'agg:{name}:{step}:{target}', step, target))
        result[name] = tuple(requests)
    return result
