"""Logical dependency-projection sizes for the research aggregation backend.

These are diagnostic sizes, not resident-memory measurements. Shared tensors
can occur in multiple declared fields and are counted once per field. No
training, validation or routing decision consumes the measurements.
"""
from __future__ import annotations

from dataclasses import replace

from deltacache.backends.group_aggregation import common, torch
from deltacache.core.canonical import canonical_json_bytes
from deltacache.state.graph_ops import delete_node


def projection_sizes(backend, state, request):
    owner=backend._check(state,request,commit=False)
    data=delete_node(state.base.data,request.target_node)
    local=common.exact_shard_data(data,state.base.shard_assignment,owner)
    def size(tensor):return tensor.nelement()*tensor.element_size()
    fields={f'train.{name}':size(getattr(local,name)) for name in ('x','y','edge_index','train_mask')}
    fields['train.seed']=len(canonical_json_bytes((state.base.seed,backend.plain.initial_seed_namespace,owner)))
    fields['refit']=len(canonical_json_bytes(backend.refits(state,request)))
    model_owners=[];sample_count=0
    if backend.refits(state,request):
        group=backend.group(owner)
        after=replace(state,base=replace(state.base,data=data))
        ids=backend._sample(after,group);sample_count=len(ids)
        fields['aggregation.sample']=size(ids)
        if len(ids) and len(group)>1:
            selected=torch.zeros(int(data.num_nodes),dtype=torch.bool);selected[ids]=True
            edges=data.edge_index[:,selected[data.edge_index[0]] & selected[data.edge_index[1]]]
            fields.update({'aggregation.x':size(data.x[ids]),'aggregation.y':size(data.y[ids]),
                'aggregation.edges':size(edges)})
            for other in group:
                if other!=owner:
                    fields[f'aggregation.model.{other}']=sum(size(t) for t in state.base.shard_models[other].state_dict().values())
                    model_owners.append(other)
    return dict(fields=fields,logical_projection_bytes=sum(fields.values()),
        model_read_owners=model_owners,training_owner=owner,aggregation_sample_count=sample_count,
        scope='Sum of raw tensors/model state/scalar values represented by declared fields; shared bytes may be counted in multiple fields; excludes hash metadata/allocator/RSS')
