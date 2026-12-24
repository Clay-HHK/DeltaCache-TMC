import unittest
from dataclasses import replace
from deltacache.execution import cold_prefix_pool as native
from deltacache.execution import profiled_pool


class Connection:
    def __init__(self,packet,*remaining_packets):
        self.incoming=[]
        for item in (packet,*remaining_packets):
            self.incoming.extend([('load',item),('go',None)])
        self.incoming.append(('close',None))
        self.sent=[]
        self.closed=False
    def recv(self):return self.incoming.pop(0)
    def send(self,message):self.sent.append(message)
    def close(self):self.closed=True


class ResourcePoolTests(unittest.TestCase):
    def test_instrumented_compact_candidates_preserve_every_fresh_prefix(self):
        from deltacache.core.transactional_prefix import TransactionalColdPrefixDeltaCache
        native.torch.set_num_threads(2)
        data=native.common.load_dataset('synthetic_smoke','.',split_seed=2024).data
        cfg=native.common.BackendConfig(dataset='synthetic_smoke',data_root='.',stream_id='resource-compact',
            seed=41169,device='cpu',num_shards=4,shard_epochs=2,hidden_channels=8)
        original=native.common.PlainGraphEraserAdapter(cfg,data)
        optimized=native.common.PlainGraphEraserAdapter(replace(cfg,reuse_owner_predictions=True),data)
        parent=original.initial_state()
        requests=tuple(native.common.requests_for(parent,'interleaved_same_owner'))[:4]
        service=TransactionalColdPrefixDeltaCache(optimized)
        state=service.initial_state(parent,dataset_sha256=parent.data._e1_dataset_sha256)
        views=service.prepare_visible_batch(state,requests,window=4)
        context=native.ColdPrefixContext.from_state(state)
        packets=[native.pickle.dumps((context,native.pack_cold_view(original,view),'native_compact',(request,)))
            for view,request in zip(views,requests)]
        connection=Connection(*packets)
        profiled_pool.worker_main(connection,native.pickle.dumps(original),'cpu',2)
        self.assertTrue(connection.closed)
        self.assertFalse(any(m[0]=='error' for m in connection.sent),connection.sent)
        results=[m for m in connection.sent if m[0]=='result']
        self.assertEqual(len(results),4)
        fresh=parent
        for message,request in zip(results,requests):
            _,step,payload,row=message
            self.assertEqual(step,request.step)
            transition=service.apply_prefix_candidate(state,request,native.pickle.loads(payload))
            state=transition.next_state
            gold=original.fresh_unlearn(fresh,request);fresh=gold.next_state
            self.assertEqual(native.pilot.backend_state_fingerprint(service.logical_state_view(state)),
                native.pilot.backend_state_fingerprint(fresh))
            self.assertEqual(native.pilot.probability_output_sha256(transition.output.probabilities),
                native.pilot.probability_output_sha256(gold.output.probabilities))
            self.assertGreater(row['digest_snapshot_bytes'],0)
            self.assertIsNone(row['cuda_event_elapsed_ms'])
            self.assertLessEqual(row['build_start_monotonic_ns'],row['build_end_monotonic_ns'])

    def test_instrumented_owner_chain_preserves_models_and_time_order(self):
        native.torch.set_num_threads(2)
        data=native.common.load_dataset('synthetic_smoke','.',split_seed=2024).data
        cfg=native.common.BackendConfig(dataset='synthetic_smoke',data_root='.',stream_id='resource-test',
            seed=41169,device='cpu',num_shards=4,shard_epochs=2,hidden_channels=8)
        backend=native.common.PlainGraphEraserAdapter(cfg,data)
        parent=backend.initial_state()
        first=tuple(native.common.requests_for(parent,'interleaved_same_owner'))
        requests=(first[0],replace(first[2],step=1))
        connection=Connection(native.pickle.dumps((None,parent,'parallel',requests)))
        profiled_pool.worker_main(connection,native.pickle.dumps(backend),'cpu',2)
        self.assertTrue(connection.closed)
        self.assertFalse(any(m[0]=='error' for m in connection.sent),connection.sent)
        service=native.pilot.GraphAwareDeltaCache(backend)
        state=parent
        results=[m for m in connection.sent if m[0]=='result']
        self.assertEqual(len(results),2)
        for message,request in zip(results,requests):
            _,step,payload,row=message
            self.assertEqual(step,request.step)
            self.assertLessEqual(row['build_start_monotonic_ns'],row['build_end_monotonic_ns'])
            self.assertLessEqual(row['build_end_monotonic_ns'],row['result_serialized_monotonic_ns'])
            self.assertEqual(row['compute_ns'],row['build_end_monotonic_ns']-row['build_start_monotonic_ns'])
            self.assertIsNone(row['cuda_event_elapsed_ms'])
            self.assertGreater(row['resident_static_input_bytes'],0)
            state=native.pilot.advance_owner(service,state,request,native.pickle.loads(payload))
        gold=backend.clone_state(parent)
        for request in requests:gold=backend.fresh_unlearn(gold,request).next_state
        self.assertEqual(native.pilot.backend_state_fingerprint(state),native.pilot.backend_state_fingerprint(gold))


if __name__=='__main__':unittest.main()
