"""Integration checks for owner-chain computation and ordered state merge."""
import unittest

from deltacache.execution import owner_chain_pool as pilot


class OwnerChainChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pilot.torch.set_num_threads(2)
        data = pilot.common.load_dataset('synthetic_smoke', '.', split_seed=2024)
        config = pilot.common.BackendConfig(dataset='synthetic_smoke',data_root='.',stream_id='chain-test',
                    seed=41169,device='cpu',num_shards=4,shard_epochs=2,hidden_channels=8)
        cls.backend = pilot.common.PlainGraphEraserAdapter(config,data.data)
        cls.parent = cls.backend.initial_state()
        cls.service = pilot.GraphAwareDeltaCache(cls.backend,auto_publish_query_cache=False)
        cls.requests = pilot.common.requests_for(cls.parent,'interleaved_same_owner')[:4]

    def test_interleaved_chains_match_every_fresh_prefix(self):
        jobs = pilot.owner_jobs(self.backend,self.parent,self.requests)
        self.assertEqual([[r.step for r in j] for j in jobs],[[0,2],[1,3]])
        results = {}
        for job in jobs:
            local = self.backend.clone_state(self.parent)
            for request in job:
                owner,model,_ = self.backend.retrain_owner(local,request)
                results[request.step] = {'request_id':request.request_id,'target':request.target_node,
                    'owner':owner,'base_version':local.shard_versions[owner],'model':model}
                local = self.service._logical_successor(local,pilot.replace(request,step=local.step),owner,model)
        current = self.backend.clone_state(self.parent)
        reference = self.backend.clone_state(self.parent)
        for request in self.requests:
            current = pilot.advance_owner(self.service,current,request,results[request.step])
            fresh = self.backend.fresh_unlearn(reference,request)
            reference = fresh.next_state
            self.assertEqual(pilot.backend_state_fingerprint(current),pilot.backend_state_fingerprint(reference))
            self.assertEqual(pilot.probability_output_sha256(self.backend.ensemble_output(current).probabilities),
                             pilot.probability_output_sha256(fresh.output.probabilities))

    def test_stale_owner_result_rejected(self):
        request = self.requests[0]
        owner,model,_ = self.backend.retrain_owner(self.parent,request)
        bad = {'request_id':request.request_id,'target':request.target_node,'owner':owner,'base_version':1,'model':model}
        with self.assertRaisesRegex(ValueError,'binding/version'):
            pilot.advance_owner(self.service,self.parent,request,bad)

    def test_shared_evaluation_node_is_not_an_independent_job(self):
        target = int(self.parent.data.test_mask.nonzero(as_tuple=True)[0][0])
        bad = pilot.DeletionRequest('shared-test',0,target)
        with self.assertRaisesRegex(ValueError,'retained training'):
            pilot.owner_jobs(self.backend,self.parent,[bad])

    def test_window_visibility_and_duplicate_targets_are_enforced(self):
        with self.assertRaises(ValueError):
            pilot.owner_jobs(self.backend,self.parent,self.requests+self.requests[:1])
        with self.assertRaises(ValueError):
            pilot.owner_jobs(self.backend,self.parent,[self.requests[0],self.requests[0]])


if __name__ == '__main__':
    unittest.main()
