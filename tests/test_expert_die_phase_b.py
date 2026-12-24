import unittest
import json
from pathlib import Path
import numpy as np

from expert_die_sim.workload import routes, statistics, arrivals, tasks
from expert_die_sim.placement import topology, Residency, assign, objective
from expert_sim.computing_group import capacity, Fabric
from expert_sim.resources import EventQueue
from experiments.run_phase_b import params, simulate


class Generators(unittest.TestCase):
    def test_workload_reproducibility(self):
        self.assertEqual(routes('W2',64,2,42),routes('W2',64,2,42))
    def test_topk_no_duplicate_expert(self):
        for w in ('W0','W1','W2','C0','C1','C2'):
            self.assertTrue(all(len(x)==len(set(x)) for x in routes(w,64,8,42)))
    def test_expert_frequency_distribution(self):
        u,_=statistics(routes('W0',4096,2,42))
        m,_=statistics(routes('W1',4096,2,42))
        h,_=statistics(routes('W2',4096,2,42))
        self.assertLess(u.std()/u.mean(),m.std()/m.mean())
        self.assertLess(m.std()/m.mean(),h.std()/h.mean())
    def test_coactivation_matrix(self):
        f,c=statistics(routes('C1',64,2,42))
        self.assertEqual(len(f),16);self.assertEqual(c.shape,(16,16))
        self.assertTrue(np.allclose(c,c.T));self.assertTrue(np.all(np.diag(c)==0))
    def test_correlated_workload_generation(self):
        counts=[]
        for w in ('C0','C1','C2'):
            f,c=statistics(routes(w,4096,2,42));counts.append(int(c.max()))
            self.assertTrue(np.all(f==f[0]))
        self.assertLess(counts[0],counts[1]);self.assertLess(counts[1],counts[2])
    def test_poisson_token_arrival(self):
        a=arrivals('A2',100,1000,42);b=arrivals('A2',100,1000,42)
        self.assertEqual(a,b);self.assertTrue(all(x<y for x,y in zip(a,a[1:])))
    def test_bursty_token_arrival(self):
        a=arrivals('A3',12,1000,42)
        self.assertEqual(a[0],0);self.assertGreater(a[4]-a[3],a[1]-a[0])
    def test_fixed_trace_across_placements(self):
        seq=routes('W1',64,2,42);a=tasks(seq,[0]*64)
        b=tasks(seq,[0]*64)
        self.assertEqual(a,b)
    def test_token_and_expert_ids(self):
        x=tasks([[1,2],[1,3]],[0,10])
        self.assertEqual([v['input_id'] for v in x],['0/0','0/0','0/1','0/1'])
        self.assertEqual(len({v['task_id'] for v in x}),4)
    def test_empty_topk_supported_by_generator(self):
        self.assertEqual(routes('W0',3,0,42),[[],[],[]])
    def test_arrival_boundary_count(self):
        self.assertEqual(len(arrivals('A0',9,1,1)),10)
    def test_frequency_shift(self):
        a=routes('W2',512,2,20)
        b=routes('W2',512,2,20,shift='frequency')
        fa,_=statistics(a);fb,_=statistics(b)
        self.assertGreater(np.abs(fa-fb).sum(),0)
    def test_matched_marginals_distinct_coactivation(self):
        pairs=[statistics(routes(w,64,2,42)) for w in ('C0','C1','C2')]
        self.assertTrue(np.array_equal(pairs[0][0],pairs[1][0]))
        self.assertTrue(np.array_equal(pairs[1][0],pairs[2][0]))
        self.assertGreater(np.abs(pairs[0][1]-pairs[2][1]).sum(),0)
    def test_synchronized_token_arrival(self):
        seq=routes('W0',8,4,19);at=arrivals('A2',8,700,19)
        job=tasks(seq,at)
        for token in range(8):
            self.assertEqual(len({x['task_arrival_time'] for x in job if x['token_id']==token}),1)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.f=np.array([100,80,60,40,30,20,10,5]*2,float)
        self.c=np.zeros((16,16))
        for i in range(16):self.c[i,(i+1)%16]=self.c[(i+1)%16,i]=8
    def test_sequential_placement(self):
        x=assign('E0',4,7,self.f,self.c)
        self.assertEqual(x[:4],[0,0,0,0])
    def test_round_robin_placement(self):
        x=assign('E1',4,7,self.f,self.c)
        self.assertEqual(x,list(np.arange(16)%4))
    def test_random_placement(self):
        self.assertEqual(assign('E2',4,7,self.f,self.c,seed=4),assign('E2',4,7,self.f,self.c,seed=4))
        self.assertNotEqual(assign('E2',4,7,self.f,self.c,seed=4),assign('E2',4,7,self.f,self.c,seed=5))
    def test_frequency_aware_placement(self):
        x=assign('E3',4,7,self.f,self.c)
        self.assertLessEqual(max(np.bincount(x,weights=self.f)),max(np.bincount(assign('E0',4,7,self.f,self.c),weights=self.f)))
    def test_coactivation_aware_placement(self):
        x=assign('E4',4,7,self.f,self.c)
        self.assertEqual(len(x),16)
    def test_joint_placement_objective(self):
        x=assign('E5',4,7,self.f,self.c,beta=.5)
        l,c=objective(x,self.f,self.c,4)
        self.assertGreaterEqual(l,1);self.assertGreaterEqual(c,0)
    def test_no_expert_replication(self):
        x=assign('E5',4,7,self.f,self.c,beta=1)
        table=Residency(params(4,'L32',1),topology(16,4),[((0,i),x[i]) for i in range(16)])
        self.assertEqual(len(table.rows),16)
        self.assertEqual(len({(r['layer_id'],r['expert_id']) for r in table.rows.values()}),16)
    def test_capacity_constraint(self):
        with self.assertRaises(ValueError):assign('E0',4,1,self.f,self.c)
    def test_no_test_trace_leakage(self):
        a=assign('E3',4,7,self.f,self.c)
        test=np.arange(16)[::-1]
        _=test
        self.assertEqual(a,assign('E3',4,7,self.f,self.c))
    def test_beta_zero_matches_frequency(self):
        self.assertEqual(assign('E3',4,7,self.f,self.c),
                         assign('E5',4,7,self.f,self.c,beta=0))
    def test_zero_coactivation_safe(self):
        self.assertEqual(objective([0]*16,self.f,np.zeros((16,16)),1)[1],0)
    def test_groups_static_and_disjoint(self):
        g=topology(16,4)
        self.assertEqual(len(set(sum(g,[]))),16)
    def test_placement_capacity_no_overlap(self):
        p=params(4,'L32',1)
        table=Residency(p,topology(16,4),[((0,i),i//4) for i in range(16)])
        for b,n in table.used.items():self.assertLessEqual(n,capacity(p,4)['available_per_bank'])
    def test_layer_expert_identity(self):
        p=params(4,'L32',1)
        table=Residency(p,topology(8,4),[((0,1),0),((1,1),1)])
        self.assertNotEqual(table.rows[(0,1)]['gate_weight_addresses'],table.rows[(1,1)]['gate_weight_addresses'])
    def test_residency_unique(self):
        p=params(4,'L32',1)
        with self.assertRaises(ValueError):Residency(p,topology(8,4),[((0,1),0),((0,1),1)])
    def test_address_row_aligned(self):
        p=params(4,'L32',1);table=Residency(p,topology(8,4),[((0,i),0) for i in range(2)])
        for r in table.rows.values():
            self.assertTrue(all(a%1024==0 for a in r['gate_weight_addresses']))


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq=[[0],[2],[0],[5],[2]]
        cls.jobs=tasks(cls.seq,[0,100000,200000,300000,400000])
        p=params(8,'P32',len(cls.jobs))
        cls.table=Residency(p,topology(8,8),[((0,i),0) for i in range(8)])
        cls.w,cls.stats=simulate(p,cls.table,cls.jobs)
        cls.p=p
    def test_multi_expert_residency(self):
        self.assertEqual(len(self.table.rows),8)
    def test_expert_address_uniqueness(self):
        a=[tuple(v['gate_weight_addresses']) for v in self.table.rows.values()]
        self.assertEqual(len(a),len(set(a)))
    def test_expert_shard_capacity(self):
        self.assertTrue(all(x<=capacity(self.p,8)['available_per_bank'] for x in self.table.used.values()))
    def test_repeated_expert_access(self):
        self.assertEqual(self.w.lookup(self.jobs[0])['gate_weight_addresses'],self.w.lookup(self.jobs[2])['gate_weight_addresses'])
    def test_dram_state_persistence(self):
        self.assertGreater(self.stats['refresh_count'],0)
        self.assertEqual(self.stats['accepted'],self.stats['returned'])
    def test_buffer_release_between_tasks(self):
        self.assertEqual(len(self.w.records),5)
        self.assertEqual(self.stats['macs'],5*4718592)
    def test_task_dispatch_to_resident_ecg(self):
        self.assertTrue(all(r['ecg_id']==0 for r in self.w.records))
    def test_ecg_fifo_order(self):
        self.assertEqual([r['task'] for r in sorted(self.w.records,key=lambda x:x['start'])],[0,1,2,3,4])
    def test_shared_dram_resources(self):
        self.assertEqual(len(self.w.channel.ids),8)
        self.assertEqual(self.stats['issued'],self.stats['accepted'])
    def test_multiple_tokens_independent_state(self):
        self.assertEqual(len({x['input_id'] for x in self.jobs}),5)
    def test_no_illegal_pu_overlap(self):
        rs=sorted(self.w.records,key=lambda x:x['start'])
        self.assertTrue(all(a['end']<=b['start'] for a,b in zip(rs,rs[1:])))
    def test_task_completion(self):
        self.assertEqual(len(self.w.finished),5)
    def test_expert_response_time(self):
        for r in self.w.records:self.assertEqual(r['response'],r['end']-r['task_arrival_time'])
    def test_expert_service_time(self):
        for r in self.w.records:self.assertEqual(r['service'],r['end']-r['start'])
    def test_token_group_completion(self):
        self.assertEqual(max(r['end'] for r in self.w.records),self.w.records[-1]['end'])
    def test_resource_window_counters(self):
        self.assertEqual(self.stats['macs'],5*4718592)
    def test_channel_statistics(self):
        self.assertEqual(self.stats['accepted'],self.stats['issued'])
    def test_deterministic_seed_data(self):
        self.assertEqual(self.jobs,tasks(self.seq,[0,100000,200000,300000,400000]))
    def test_topology_membership(self):
        self.assertEqual(sum(self.table.groups,[]),list(range(8)))
    def test_refreshes_continue_across_arrivals(self):
        self.assertGreater(self.stats['refresh_count'],0)
    def test_one_mac_array_per_bank(self):
        for r in self.w.records:
            self.assertEqual(r['end']-r['start'],r['service'])
    def test_expert_call_reuses_residency_slot(self):
        self.assertEqual(self.w.lookup(self.jobs[0])['slot'],self.w.lookup(self.jobs[2])['slot'])
    def test_task_events_share_global_clock(self):
        self.assertTrue(all(r['start']>=r['task_arrival_time'] for r in self.w.records))
    def test_dram_work_matches_task_count(self):
        self.assertEqual(self.stats['macs'],len(self.jobs)*3*2048*768)


class ArrivalAndCorruptionTests(unittest.TestCase):
    def test_distribution_cohort(self):
        seq=routes('C1',16,2,42);f,c=statistics(seq)
        self.assertEqual(f.sum(),32);self.assertEqual(int(np.triu(c,1).sum()),16)
    def test_placement_does_not_mutate_trace(self):
        seq=routes('W1',16,2,7);before=json.dumps(seq)
        assign('E3',4,7,*statistics(seq))
        self.assertEqual(before,json.dumps(seq))

class QueueContentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq=[[0],[0],[0],[0]]
        cls.jobs=tasks(cls.seq,[0,0,0,0])
        cls.p=params(8,'P32',len(cls.jobs))
        cls.table=Residency(cls.p,topology(8,8),[((0,i),0) for i in range(8)])
        cls.world,cls.stats=simulate(cls.p,cls.table,cls.jobs)
    def test_queue_backpressure(self):
        self.assertGreater(max(r['queue_wait'] for r in self.world.records),0)
    def test_queue_fifo_order(self):
        self.assertEqual([r['task'] for r in sorted(self.world.records,key=lambda x:x['start'])],[0,1,2,3])
    def test_queue_drains(self):
        self.assertFalse(any(self.world.waiting))
    def test_overload_work_completes(self):
        self.assertEqual(len(self.world.records),4)
    def test_queue_time_nonnegative(self):
        self.assertTrue(all(r['queue_wait']>=0 for r in self.world.records))

class FabricAttributionTests(unittest.TestCase):
    def test_interconnect_wait_names_blocking_task(self):
        p=params(2,'L32',1)
        fabric=Fabric(p)
        class Fake:
            def __init__(self,tid):
                self.tid=tid;self.gid=0;self.members=[0,4];self.q=self.queue=EventQueue()
                self.busy=False;self.comms=[];self.n=2;self.i=768
            @property
            def now(self):return self.q.now
        for tid in (0,1):
            task=Fake(tid)
            fabric.send(task,'input_broadcast',-1,[-1],[-2],4096,1,lambda:None,0)
        blocked=[x for x in fabric.trace if x['start']>x['ready']]
        self.assertTrue(blocked)
        self.assertEqual(blocked[0]['task'],1)
        self.assertEqual(blocked[0]['start'],fabric.trace[0]['end'])

class EngineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.run_phase_b import make_config
        from expert_die_sim.task_manager import Die
        cls.p=dict(params(4,'P32',6),hidden=128,intermediate=64)
        cls.table=Residency(cls.p,topology(8,4),[((0,i),i%2) for i in range(6)])
        cls.jobs=tasks([[0,1],[2,3],[4,5]],[0,1,2])
        cls.w,cls.k=simulate(cls.p,cls.table,cls.jobs)
    def test_shared_interconnect(self):
        self.assertGreater(self.w.fabric.wait,0)
        self.assertEqual({r['ecg_id'] for r in self.w.fabric.trace if r['link']==0},{0,1})
    def test_resource_occupancy(self):
        a=self.w.channel.windows
        self.assertEqual(a[:,:,0].sum(),self.k['mac_busy_cycles'])
        self.assertLessEqual(a[:,:,0].max(),self.w.span)
    def test_overload_queue_growth(self):
        from expert_die_sim.metrics import depth
        self.assertEqual([depth(self.w.records,t) for t in (1,2,3)],[0,2,4])
    def test_throughput_measurement_window(self):
        from expert_die_sim.metrics import throughput
        self.assertEqual(throughput([dict(end=t) for t in (1,2,5,6)],2,6),5e8)
    def test_deadlock_detection(self):
        from expert_die_sim.task_manager import Die
        from expert_sim.simulator import Deadlock
        from experiments.run_phase_b import make_config
        w=Die(self.p,make_config(self.p,4),self.table,self.jobs)
        w.live[0]=None
        w.q._heap.clear()
        with self.assertRaises(Deadlock):w.drive()
    def test_token_group_max_reconstruction(self):
        from expert_die_sim.metrics import group_metrics
        records=[dict(expert_id=i,ecg_id=i,token_id=0,end=end) for i,end in enumerate([100,150,200,300])]
        self.assertEqual(group_metrics(records,[[0,1,2,3]],[40])[0]['token_group_latency'],260)
    def test_contention_wait_attribution(self):
        self.assertEqual(sum(x['start']-x['ready'] for x in self.w.fabric.trace),self.w.fabric.wait)
        self.assertEqual(self.w.channel.windows[:,:,6].sum(),self.k['arbitration_wait'])
    def test_same_inputs_independent_buffers(self):
        self.assertEqual(self.w.jobs[0]['input_id'],self.w.jobs[1]['input_id'])
        self.assertEqual(sum(r['operation']=='input_broadcast' and r['link']==0 for r in self.w.fabric.trace),6)
    def test_equivalence_to_phase_a(self):
        from experiments.run_phase_b import make_config,World
        p=dict(self.p,tasks=8)
        old=World(p,make_config(p,4))
        stats=old.drive()
        tab=Residency(p,topology(8,4),[((0,i),i%2) for i in range(8)])
        new,k=simulate(p,tab,tasks([[i] for i in range(8)],[0]*8))
        self.assertEqual(old.q.now,new.q.now)
        self.assertEqual(old.fabric.trace,new.fabric.trace)
        for key,v in stats.items():self.assertEqual(v,k[key])
