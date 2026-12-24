import unittest
import numpy as np
from deltacache.workloads.online_traces import targets, queries, arrivals, trace_seeds, registry


class ServiceWorkloadTests(unittest.TestCase):
    def test_unique_capacity_and_declared_hot_fraction(self):
        owner=np.repeat(np.arange(20),600);mask=np.ones(len(owner),dtype=bool)
        for workload in ('uniform','repeated','hot90'):
            value=targets(mask,owner,count=512,workload=workload,stream_seed=191)
            self.assertEqual(len(value),len(set(value)))
            self.assertEqual(value,targets(mask,owner,count=512,workload=workload,stream_seed=191))
            self.assertTrue(all(mask[i] for i in value))
            if workload=='hot90':self.assertEqual(sum(owner[i]==0 for i in value),461)
        with self.assertRaisesRegex(ValueError,'Insufficient'):
            targets(np.ones(100,dtype=bool),np.arange(100)%20,count=64,workload='hot90',stream_seed=1)
        with self.assertRaises(ValueError):targets(mask,owner,count=len(owner)+1,workload='uniform',stream_seed=1)

    def test_query_nodes_and_seed_separation(self):
        seeds=trace_seeds('pubmed',41169,'uniform',1)
        self.assertEqual(len(set(seeds.values())),3)
        self.assertNotEqual(seeds,trace_seeds('pubmed',41169,'uniform',2))
        value=queries(np.arange(50),count=7,query_seed=seeds['queries'])
        self.assertEqual(len(value),7)
        self.assertTrue(all(len(set(step[0]))==32 and set(step[0])<=set(range(50)) for step in value))

    def test_common_absolute_arrivals_scaling_and_bursts(self):
        for pattern in ('poisson','burst'):
            slow=arrivals(count=512,rate=2,pattern=pattern,arrival_seed=33)
            fast=arrivals(count=512,rate=4,pattern=pattern,arrival_seed=33)
            self.assertEqual(tuple(sorted(slow)),slow)
            self.assertTrue(all(abs(a-2*b)<=1 for a,b in zip(slow,fast)))
            self.assertGreater(slow[0],0)
            if pattern=='burst':
                self.assertEqual(len(set(slow)),64)
                self.assertTrue(all(len(set(slow[i:i+8]))==1 for i in range(0,512,8)))
        for rate in (0,-1,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):arrivals(count=8,rate=rate,pattern='poisson',arrival_seed=1)

    def test_protocol_matrix_is_fixed_and_no_method_specific_arrivals(self):
        value=registry()
        self.assertEqual(len(value['parameter_points']),8)
        self.assertEqual(value['online_pilot']['expected_cells'],12)
        self.assertEqual(value['representative_episodes'],[1,2,3,4,5])
        self.assertEqual(len(value['online_representatives']),3)


if __name__=='__main__':unittest.main()
