import unittest,tempfile
from experiments.run_ecg import *
from experiments.run_v31_microbenchmarks import micro,records

class Streams(unittest.TestCase):
    def run_mb(self,**kw):
        with tempfile.TemporaryDirectory() as path:
            return micro('test',D=Path(path),**kw)
    def test_v3_regression(self):
        for l,t in [(8,1009009),(16,1008596)]:
            p=settings(model='M0',lanes=l,fifo=128,z=l*2,private=l*2,input='I2-Free',net=l*2)
            self.assertEqual(compute((None,'regression',p,False))['total_cycles'],t)
    def test_local_stream_requires_active_row(self):
        self.assertEqual(self.run_mb()['first_issue_ps'],16000)
    def test_local_stream_row_boundary(self):
        r=self.run_mb(sequence=[(0,2048)])
        self.assertEqual((r['act_count'],r['pre_count']),(2,1))
    def test_local_stream_bandwidth(self):
        for rate in [4,16,128]:self.assertEqual(self.run_mb(rate=rate)['local_transfer_cycles'],1024//rate)
    def test_act_pre_timing(self):
        self.assertEqual(self.run_mb(sequence=[(0,32),(1024,32),(0,32)])['act_count'],3)
    def test_activation_constraints(self):
        self.assertEqual(self.run_mb(ids=list(range(8)))['act_count'],8)
    def test_refresh_interrupt(self):
        self.assertGreater(self.run_mb(sequence=[(0,24576)],rate=4)['refresh_count'],0)
    def test_local_stream_parallelism_limit(self):
        self.assertEqual(self.run_mb(ids=range(4),model='M2',active=2)['concurrent_streaming_bank_count'],2)
    def test_aggregate_bandwidth_limit(self):
        self.assertEqual(self.run_mb(ids=range(4),model='M2',aggregate=48)['peak_channel_bytes'],48)
    def test_weight_fifo_backpressure(self):
        self.assertGreater(self.run_mb(fifo=64,lanes=1)['fifo_backpressure_cycles'],0)
    def test_no_duplicate_weight_delivery(self):
        self.assertEqual(self.run_mb(gran=16,rate=4)['returned'],64)
    def test_backend_draining(self):
        r=self.run_mb(gran=64,lanes=2)
        self.assertEqual((r['accepted'],r['returned'],r['macs']),(16,16,512))
    def test_startup(self):
        self.assertEqual(self.run_mb(startup=9)['first_issue_ps'],25000)
    def test_refresh_partial_slot(self):
        r=self.run_mb(sequence=[(0,24576)],gran=64,rate=4)
        self.assertEqual(r['returned'],384)
    def test_mac_continues_during_arbitration(self):
        r=self.run_mb(ids=range(4),model='M2',active=1,lanes=2)
        self.assertGreater(r['mac_busy_cycles'],r['local_transfer_cycles'])

def small(pl='G4',**kw):
    p=settings(placement=pl,hidden=136,intermediate=72,**kw)
    w=World(p,make_config(p,len(partition(p)[0])))
    w.k=w.drive()
    return w
class Groups(unittest.TestCase):
    def test_ecg_size_1(self):self.assertEqual(small('G1').k['macs'],29376)
    def test_ecg_size_2(self):self.assertEqual(small('G2').k['macs'],29376)
    def test_ecg_size_4(self):self.assertEqual(small('G4').k['macs'],29376)
    def test_ecg_size_8(self):self.assertEqual(small('G8').k['macs'],29376)
    def test_weight_coverage(self):
        for l in 'AB':self.assertEqual(validate_map(settings(layout=l),[0,4,8,12],*bridge()),294912)
    def test_total_mac_count(self):
        self.assertEqual(sum(e.get('useful_macs',0) for e in small('G8',layout='A').tasks[0].events),29376)
    def test_layout_a_reduction(self):self.assertEqual(small(layout='A').records[0]['reduction'],3*136*4)
    def test_layout_b_all_gather(self):self.assertEqual(small('G8').records[0]['gather'],7*72*2)
    def test_single_bank_no_intermediate_communication(self):
        for l in 'AB':self.assertEqual(set(v['operation'] for v in small('G1',layout=l).fabric.trace),{'output_collection'})
    def test_physical_bank_ownership(self):
        self.assertEqual([v>>24 for v in small('G4x2').records[0]['base_addresses']],[0,1,4,5])
    def test_inter_bg_address_mapping(self):
        self.assertEqual(validate_map(settings(),[0,4],*bridge()),294912)
    def test_intra_bg_arbitration(self):
        w=small('G1',tasks=8,preloaded=False)
        check_links(w.fabric.trace)
        self.assertGreater(w.fabric.wait,0)
    def test_inter_bg_arbitration(self):
        w=small('G4x4');check_links(w.fabric.trace)
        self.assertTrue(any(v['link']=='X' for v in w.fabric.trace))
    def test_communication_sender_count(self):
        self.assertEqual(small('G2').fabric.trace[0]['setup'],12)
    def test_hierarchical_all_gather(self):
        w=small('G4x4')
        self.assertEqual(sum(v['bytes'] for v in w.fabric.trace if v['link']=='X' and v['operation']=='all_gather'),432)
    def test_hierarchical_reduction(self):
        w=small('G8',layout='A')
        self.assertEqual(sum(v['bytes'] for v in w.fabric.trace if v['link']=='X' and v['operation']=='reduction_input'),4*136*4)
        self.assertEqual(sum(e.get('useful_adds',0) for e in w.tasks[0].events),136*7)
    def test_no_free_cross_bg_broadcast(self):
        self.assertGreater(small('G4x4',inter=4).q.now,small('G4x4',inter=32).q.now)
    def test_output_collection(self):
        self.assertEqual(small('G8').records[0]['output_bytes'],136*4)
    def test_expert_shard_capacity(self):
        self.assertEqual([capacity(settings(),n)['experts_per_ecg'] for n in (1,2,4,8)],[1,3,7,14])
    def test_capacity_infeasible(self):
        with self.assertRaisesRegex(ValueError,'CAPACITY_INFEASIBLE'):Placement(settings(loss=50),[0])
    def test_multi_expert_address_overlap(self):
        self.assertEqual(allocation(settings(),8,*bridge())['verified_matrix_ranges'],336)
    def test_non_overlapping_ecg_membership(self):
        with self.assertRaises(ValueError):Channel(settings(),[0,0],64)
    def test_shared_dram_controller(self):
        w=small('G1',tasks=8,model='M0')
        self.assertEqual(len(set(id(s.w.channel) for s in w.tasks)),1)
        self.assertGreaterEqual(w.q.now,(w.k['issued']-1)*2*.769)
    def test_multi_ecg_resource_contention(self):
        self.assertGreater(small('G2',tasks=8,model='M2',active=1).k['arbitration_wait'],0)
    def test_independent_task_state(self):
        w=small('G1',tasks=8)
        self.assertEqual(len({id(t.banks[0].storage['input']) for t in w.tasks}),8)
    def test_equal_workload_completion(self):
        for pl in BASIC:
            w=small(pl,tasks=8,preloaded=False)
            self.assertEqual((w.k['macs'],len(w.records)),(8*29376,8))
            self.assertEqual({r['task'] for r in w.records},set(range(8)))
    def test_deadlock_detection(self):
        p=settings(hidden=64,intermediate=32)
        c=make_config(p);c.buffer['activation_temp_bytes']=2
        with self.assertRaises(Deadlock):World(p,c).drive()
