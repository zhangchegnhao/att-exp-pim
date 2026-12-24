import unittest,tempfile
from pathlib import Path
from collections import Counter
from tests.test_v3_fixed import small
from expert_sim.memory.address_mapping import *
from expert_sim.memory import backend
from expert_sim.simulator import ExpertSimulator,Deadlock
from experiments.v3_common import csv,bridge
from experiments.run_weight_mapping import validate
class Address(unittest.TestCase):
    def test_address_roundtrip(self):
        for layout in 'AB':
            for o in range(3):
                m=Mapping(layout,o)
                for (op,r,b),(a,c,n) in m.dots.items():
                    x=Logical(0,op,r,c+n-1,b)
                    self.assertEqual(m.inverse(m.address(x)),x)
    def test_bank_ownership(self):
        m=Mapping()
        self.assertTrue(all(decode(a).bank==b for (_,_,b),(a,c,n) in m.dots.items()))
    def test_row_boundary(self):
        self.assertEqual((decode(1022)[5:],decode(1024)[5:]),((0,31,30),(1,0,0)))
    def test_transaction_alignment(self):
        self.assertTrue(all(a%32==0 for a,c,n in Mapping('A',1,36,16).dots.values()))
    def test_weight_coverage(self):
        self.assertEqual(validate(Mapping('B',2),*bridge())['unique_weights'],4718592)
    def test_no_address_overlap(self):
        self.assertEqual(validate(Mapping('A',1),*bridge())['distinct_transactions'],294912)
    def test_padding_accounting(self):
        m=Mapping('A',2)
        self.assertIsNone(m.inverse(m.dots['Down',0,0][0]+384))
        self.assertEqual(m.allocated-m.useful,5242880)
    def test_pim_command_scope(self):
        self.assertEqual([len(scope(op,decode(0))) for op in ('AB','SB','PB','RD')],[64,16,2,1])

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def check_trace(p,c):
    m=Mapping(c.mapping['layout'],0,36,16,2)
    req=rows(p/'weight_request_trace.csv');ret=rows(p/'weight_completion_trace.csv')
    got={v['request_id']:v for v in ret}
    assert len(got)==len(req)==len(ret)
    expected=set()
    for (op,r,b),(_,lo,n) in m.dots.items():
        expected.update((op,r,col,b) for col in range(lo,lo+n))
    used=set()
    for v in req:
        f=got[v['request_id']]
        assert f['bank_id']==v['bank_id']
        assert int(v['earliest_issue_ps'])<=int(v['accepted_ps'])<int(f['command_issue_ps'])
        assert int(f['completion_ps'])==int(f['command_issue_ps'])+21*769
        assert int(f['fifo_pu_cycle'])==(int(f['completion_ps'])+999)//1000
    for beat in rows(p/'mac_beat_trace.csv'):
        rid=beat['request_id'];v=req[int(rid)-1]
        assert int(beat['pu_cycle'])>=int(got[rid]['fifo_pu_cycle'])
        col=int(beat['global_column'])
        for k in range(int(beat['elements'])):
            x=(beat['operation'],int(beat['global_row']),col+k,int(beat['bank_id']))
            assert x not in used and m.inverse(int(v['physical_address'])+2*(col+k-int(v['column_start'])))==(0,*x)
            used.add(x)
    assert used==expected
class Joint(unittest.TestCase):
    def test_mac_waits_for_weight(self):
        x=backend('ramulator',pu_ps=769).open()
        self.addCleanup(x.close)
        x.submit(0,16)
        self.assertEqual(x.step(41),0)
        self.assertEqual(x.step(42),1)
        self.assertEqual(x.out[1],41)
    def test_mac_waits_for_operand(self):
        x=backend('fixed',latency=0).open(mode=3,chunk=32)
        self.addCleanup(x.close)
        x.submit(0,16)
        self.assertEqual(x.step(1),0)
        self.assertEqual(x.step(2),1)
    def test_no_duplicate_mac_execution(self):
        for layout in 'AB':
            with tempfile.TemporaryDirectory() as p:
                c=small();c.mapping['layout']=layout
                r=ExpertSimulator(c,memory=backend('ramulator',trace=p)).run()
                check_trace(Path(p),c)
                self.assertGreater(32*r.metrics['returned'],2*r.metrics['macs'])
    def test_fau_dependency(self):
        r=ExpertSimulator(small(),memory=backend('ramulator')).run()
        ends={}
        for v in r.events:
            if v['bank_id']<0:continue
            k=(v['bank_id'],v['element_id'])
            for op in {'SiLU':['Gate'],'MUL':['Up','SiLU']}.get(v['operation'],[]):
                self.assertGreaterEqual(v['start_cycle'],ends[k,op])
            ends[k,v['operation']]=v['end_cycle']
    def test_gather_readiness(self):
        r=ExpertSimulator(small(),memory=backend('ramulator')).run()
        self.assertGreaterEqual(min(v['request_cycle'] for v in r.events if v['operation']=='Down'),r.metrics['full_z_ready'])
    def test_output_buffer_ownership(self):
        c=small();c.buffer['output_buffer_count']=1
        r=ExpertSimulator(c,memory=backend('ramulator')).run()
        self.assertTrue(all(0<=v['occupied_bytes']<=v['allocated_bytes']<=v['capacity_bytes'] for v in r.buffers))
    def test_end_to_end_completion(self):
        s=ExpertSimulator(small(),memory=backend('ramulator'))
        r=s.run()
        self.assertEqual(s.delivered,set(range(3)))
        self.assertEqual(r.metrics['final_output_collection_bytes'],144)
        self.assertEqual(r.metrics['total_cycles'],r.communication[-1]['end_cycle'])
    def test_deadlock_detection(self):
        c=small();c.buffer['activation_temp_bytes']=2
        with self.assertRaises(Deadlock):ExpertSimulator(c,memory=backend('ramulator')).run()
    def test_single_bank_gemv(self):
        x=backend('ramulator',pu_ps=769).open()
        self.addCleanup(x.close)
        for r in range(4):
            x.submit(0,2048,4096*r,r=r)
            self.assertEqual(x.step(50000),1)
        self.assertEqual(x.stats()['macs'],8192)
        self.assertEqual(x.stats()['returned'],512)
