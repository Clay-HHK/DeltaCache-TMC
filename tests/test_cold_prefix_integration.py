"""Native cold-prefix/D3 storage integration, exact prediction invalidation."""
import hashlib
import sys
import unittest
from dataclasses import replace
from pathlib import Path

from deltacache.execution import runner_common as common
from deltacache.core import ColdPrefixDeltaCache, D3ProtocolError, D3CandidateRejected
from deltacache.core.cold_prefix import COLD_PREFIX_SCHEMA, ColdPrefixContext, prepare_cold_prefix_views
from deltacache.core.canonical import decode_parameter_delta, model_fingerprint


class ColdPrefixIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.torch.set_num_threads(2)
        cls.data=common.load_dataset('synthetic_smoke','.',split_seed=2024).data
        cls.config=common.BackendConfig(dataset='synthetic_smoke',data_root='.',stream_id='native-test',
            seed=41169,device='cpu',num_shards=4,shard_epochs=2,hidden_channels=8)
        cls.slow=common.PlainGraphEraserAdapter(cls.config,cls.data)
        cls.parent=cls.slow.initial_state()
        cls.requests=common.requests_for(cls.parent,'interleaved_same_owner')

    def setUp(self):
        self.fast=common.PlainGraphEraserAdapter(replace(self.config,reuse_owner_predictions=True),self.data)
        self.service=ColdPrefixDeltaCache(self.fast)
        self.state=self.service.initial_state(self.parent,dataset_sha256='a'*64)

    def first_candidate(self):
        view=self.service.prepare_prefix_batch(self.state,self.requests[:4])[0]
        return self.service.build_prefix_candidate(self.state,view,self.requests[0])

    def assert_output(self,actual,expected):
        for name in ('probabilities','parameters','eval_mask'):
            self.assertEqual(getattr(actual,name).tobytes(),getattr(expected,name).tobytes(),name)
        self.assertEqual(actual.accuracy,expected.accuracy)

    def test_every_prefix_xor_base_fold_restart_and_query_match_fresh(self):
        current=self.state
        fresh=self.slow.clone_state(self.parent)
        self.fast.ensemble_output(self.service.logical_state_view(current))
        for start in (0,4):
            batch=self.requests[start:start+4]
            views=self.service.prepare_prefix_batch(current,batch)
            candidates=[self.service.build_prefix_candidate(current,v,r) for v,r in zip(views,batch)]
            for request,candidate in zip(batch,candidates):
                before=self.service.logical_state_view(current)
                owner=self.fast.owner_shard(before,request.target_node)
                transition=self.service.apply_prefix_candidate(current,request,candidate)
                reference=self.slow.fresh_unlearn(fresh,request);fresh=reference.next_state
                self.assertEqual(decode_parameter_delta(transition.transition_delta).header.base_model_fingerprint,
                                 model_fingerprint(before.shard_models[owner]))
                current=transition.next_state
                self.assertEqual(common.backend_state_fingerprint(self.service.logical_state_view(current)),common.backend_state_fingerprint(fresh))
                self.assert_output(transition.output,reference.output)
                nodes=fresh.data.test_mask.nonzero(as_tuple=True)[0][:32].numpy()
                self.assertEqual(self.service.query(current,nodes).probabilities.tobytes(),reference.output.probabilities[nodes].tobytes())
            folded=self.service.fold(current)
            restarted=self.service.restart_from_folded_state(folded)
            self.assertEqual(folded.export_folded_state(),restarted.export_folded_state())
            self.assertEqual(common.backend_state_fingerprint(self.service.logical_state_view(restarted)),common.backend_state_fingerprint(fresh))
            current=restarted
        self.assertEqual(self.fast._owner_prediction_cache.model_evaluations,12)

    def test_candidate_integrity_and_model_payload_fail_closed(self):
        c=self.first_candidate()
        for bad in (replace(c,model_payload=c.model_payload+b'x'),replace(c,header=c.header+b'x')):
            with self.assertRaises(D3ProtocolError):
                self.service.apply_prefix_candidate(self.state,self.requests[0],bad)
        payload=b'not-a-canonical-model'
        with self.assertRaises(D3ProtocolError):
            self.service.apply_prefix_candidate(self.state,self.requests[0],replace(c,model_payload=payload,sha256=hashlib.sha256(c.header+payload).hexdigest()))

    def test_request_config_dataset_owner_history_and_features_are_bound(self):
        c=self.first_candidate();request=self.requests[0]
        with self.assertRaises(D3CandidateRejected):
            self.service.apply_prefix_candidate(self.state,replace(request,request_id='different'),c)
        bad=self.service.initial_state(self.parent,dataset_sha256='b'*64)
        with self.assertRaises(D3CandidateRejected):self.service.apply_prefix_candidate(bad,request,c)
        other=common.PlainGraphEraserAdapter(replace(self.config,shard_epochs=3),self.data)
        with self.assertRaises(D3CandidateRejected):ColdPrefixDeltaCache(other).apply_prefix_candidate(self.state,request,c)
        mutated=self.slow.clone_state(self.parent);mutated.data.x[0,0]+=1
        bad=self.service.initial_state(mutated,dataset_sha256='a'*64)
        with self.assertRaises(D3CandidateRejected):self.service.apply_prefix_candidate(bad,request,c)
        views=self.service.prepare_prefix_batch(self.state,self.requests[:4])
        candidates=[self.service.build_prefix_candidate(self.state,v,r) for v,r in zip(views,self.requests)]
        current=self.state
        for r,candidate in zip(self.requests[:2],candidates[:2]):
            current=self.service.apply_prefix_candidate(current,r,candidate).next_state
        owner=self.fast.owner_shard(current.base_state,self.requests[2].target_node)
        histories=list(current.base_state.shard_history_digests)
        histories[owner]='b'*64
        current.base_state.shard_history_digests=tuple(histories)
        with self.assertRaises(D3CandidateRejected):
            self.service.apply_prefix_candidate(current,self.requests[2],candidates[2])

    def test_invalid_dependency_routes_to_real_fresh(self):
        c=self.first_candidate()
        request=replace(self.requests[0],request_id='changed')
        check,transition=self.service.route_prefix_candidate(self.state,request,c)
        self.assertEqual(check.verdict.value,'INVALID')
        self.assertEqual(transition.route.value,'FRESH_INVALID')
        self.assert_output(transition.output,self.slow.fresh_unlearn(self.parent,request).output)

    def test_wrong_prefix_order_and_duplicate_are_rejected(self):
        for bad in (self.requests[:4][::-1],self.requests[:3],[self.requests[0]]*4):
            with self.assertRaises(D3ProtocolError):self.service.prepare_prefix_batch(self.state,bad)
        views=self.service.prepare_prefix_batch(self.state,self.requests[:4])
        future=self.service.build_prefix_candidate(self.state,views[1],self.requests[1])
        with self.assertRaises(D3ProtocolError):self.service.apply_prefix_candidate(self.state,self.requests[1],future)

    def test_test_node_and_warm_start_are_not_admitted(self):
        target=int(self.parent.data.test_mask.nonzero(as_tuple=True)[0][0])
        with self.assertRaises(D3ProtocolError):
            prepare_cold_prefix_views(self.fast,self.parent,[replace(self.requests[0],target_node=target)])
        from deltacache.backends.injected import CheckpointGraphEraserAdapter
        warm=CheckpointGraphEraserAdapter(self.config,self.data)
        with self.assertRaises(TypeError):ColdPrefixDeltaCache(warm)
        with self.assertRaises(TypeError):
            CheckpointGraphEraserAdapter(replace(self.config,reuse_owner_predictions=True),self.data)

    def test_prediction_cache_detects_external_input_and_model_changes(self):
        state=self.slow.clone_state(self.parent)
        self.assert_output(self.fast.ensemble_output(state),self.slow.ensemble_output(state))
        state.data.x[0,0]+=1
        self.assert_output(self.fast.ensemble_output(state),self.slow.ensemble_output(state))
        with common.torch.no_grad():next(state.shard_models[0].parameters()).reshape(-1)[0].add_(.5)
        self.assert_output(self.fast.ensemble_output(state),self.slow.ensemble_output(state))
        state.data.edge_index=state.data.edge_index[:,2:]
        self.assert_output(self.fast.ensemble_output(state),self.slow.ensemble_output(state))
        self.assert_output(self.fast.ensemble_output(self.parent),self.slow.ensemble_output(self.parent))

    def test_legacy_candidate_interface_remains_available(self):
        legacy=common.GraphAwareDeltaCache(self.slow)
        c=legacy.build_candidate(self.state,self.requests[0])
        self.assert_output(legacy.apply_candidate(self.state,self.requests[0],c).output,
                           self.slow.fresh_unlearn(self.parent,self.requests[0]).output)

    def test_historical_import_alias_accepts_the_same_plain_backend(self):
        from deltacache.core import ColdPrefixDeltaCache as AliasService
        service=AliasService(self.fast)
        state=service.initial_state(self.parent,dataset_sha256='a'*64)
        view=service.prepare_prefix_batch(state,self.requests[:4])[0]
        candidate=service.build_prefix_candidate(state,view,self.requests[0])
        self.assert_output(service.apply_prefix_candidate(state,self.requests[0],candidate).output,
                           self.slow.fresh_unlearn(self.parent,self.requests[0]).output)


if __name__=='__main__':unittest.main()
