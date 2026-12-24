import unittest
from collections import Counter, defaultdict
from pathlib import Path
from expert_sim import ExpertSimulator,load_config
from expert_sim.simulator import Deadlock
from experiments.run_v2 import BASE,SMALL,fau,out,ports,inp
from experiments.pareto import frontier

class ExpertV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load_config(Path(__file__).resolve().parents[1]/"configs/expert_pu_v2.yaml")
        cls.tiny={"model.hidden_size":32,"model.intermediate_size":20,"mac.lanes":4,
                  "mapping.gate_up_tile_size":3,"mapping.down_output_tile_size":3,
                  "buffer.output_buffer_bytes_each":12,"buffer.z_bytes":40}
    def sim(self,ov=None,small=True,detail=True):
        s=ExpertSimulator(self.cfg,overrides=(self.tiny if small else {})|(ov or {}),detail=detail)
        s.result=s.run()
        return s
    def test_v1_regression(self):
        from experiments.run_ablation import cases
        self.assertEqual([self.sim(o,False,False).result.metrics["total_cycles"] for k,o in cases()],
                         [20091,19124,19124,19036,18604,18594,18604])
    def test_fau_joint_timing(self):
        s=self.sim(fau(),False,False)
        for op in ('SiLU','MUL'):
            for b in s.ids:
                ev=[e for e in s.events if e["operation"]==op and e["bank_id"]==b]
                self.assertEqual(sorted(e["element_id"] for e in ev),list(range(192)))
                self.assertTrue(all(e['start_cycle']>=e['ready_cycle'] for e in ev))
                self.assertTrue(all(y['start_cycle']>=x['start_cycle']+32 for x,y in zip(ev,ev[1:])))
        self.assertEqual(s.result.metrics['total_cycles'],18604)
    def test_reduced_activation_buffer(self):
        s=self.sim(SMALL,False)
        self.assertEqual(max(r['allocated_bytes'] for r in s.result.buffers if r["buffer_name"]=="activation_temp"),32)
    def test_output_tile_capacity(self):
        for n in (1,2):
            s=self.sim(out(32,n),False,False)
            self.assertEqual(s.result.metrics["output_buffer_budget_bytes"],128*n)
            self.assertEqual(s.result.metrics["output_transaction_count"],16)
        with self.assertRaises(ValueError):
            self.sim({"buffer.output_buffer_bytes_each":11})
    def test_output_buffer_ownership(self):
        s=self.sim(out(16)|{"interconnect.bandwidth_bytes_per_cycle":2},False,False)
        self.assertEqual(s.result.metrics["output_stall_cycles"],0)
        s=self.sim(out(16)|{"interconnect.bandwidth_bytes_per_cycle":1},False,False)
        self.assertGreater(s.result.metrics['output_stall_cycles'],0)
        for e in s.events:
            if e["operation"]=="Down" and e["tile_id"]>=2:
                old=next(c for c in s.comms if c["operation"]=="output_collection" and c["tile_id"]==e["tile_id"]-2)
                self.assertGreaterEqual(e["start_cycle"],old["end_cycle"])
    def test_shared_input_address_matching(self):
        for org in ('I1','I2','I3'):
            s=self.sim(inp(org,16,16,[0,1,2,3]))
            delivered=defaultdict(list)
            for e in s.input.network:
                for j in map(int,e['receivers'].split(',')):
                    delivered[j].extend((e['ready_cycle'],x) for x in range(e["offset_bytes"],e["offset_bytes"]+e["bytes"],2))
            used=Counter()
            for e in s.input.access:
                j=e["bank_id"]
                self.assertEqual(e["weight_row"],j*5+e["element_id"])
                for col in range(e["col_start"],e["col_end"]):
                    ready,off=delivered[j][used[j]]
                    self.assertEqual(off,2*(used[j]%32))
                    self.assertEqual(off,2*col)
                    self.assertLessEqual(ready,e['start_cycle'])
                    used[j]+=1
            self.assertEqual(list(used.values()),[320]*4)
    def test_shared_input_broadcast_merging(self):
        s=self.sim(inp("I2",8))
        self.assertTrue(all(e["logical_bytes"]==4*e["bytes"] for e in s.input.network))
        self.assertEqual(s.result.metrics["input_buffer_read_bytes"],640)
        self.assertEqual(s.result.metrics["input_operand_consumed_bytes"],2560)
    def test_shared_input_bandwidth(self):
        for bw in (4,8,16,32):
            s=self.sim(inp("I2",bw,16,[0,1,3,4]))
            use=Counter()
            for r in s.input.network:
                use[r["start_cycle"]]+=r["bytes"]
            self.assertLessEqual(max(use.values()),bw)
    def test_shared_input_arbitration(self):
        s=self.sim(inp("I2",8,16,[0,1,3,4]))
        self.assertGreater(s.result.metrics["input_arbitration_denied_cycles"],0)
        self.assertTrue(all(len({e["offset_bytes"] for e in s.input.access if e["bank_id"]==j})==8 for j in s.ids))
    def test_bank_input_skew(self):
        s=self.sim(inp("I2",8,16,[0,1,3,4],3,True))
        self.assertEqual(s.input.network[0]["start_cycle"],4)
        self.assertGreater(s.result.metrics["input_barrier_wait_cycles"],0)
        self.assertEqual(s.result.metrics["input_broadcast_merge_ratio"],.75)
    def test_local_chunk_buffer(self):
        s=self.sim(inp("I3",16,32))
        self.assertEqual(s.input.access[0]['start_cycle'],1)
        self.assertTrue(16<s.result.metrics['input_chunk_peak']<=32)
        self.assertTrue(all(b.storage['chunk'].available==32 for b in s.banks))
    def test_input_backpressure(self):
        s=self.sim(inp("I3",16,16))
        self.assertGreater(s.result.metrics["input_buffer_stall_cycles"],0)
        self.assertGreater(s.result.metrics["input_wait_cycles"],0)
    def test_mux(self):
        s=self.sim(inp("I2",16,path="shared")|{"interconnect.bandwidth_bytes_per_cycle":4})
        for r in s.input.network:
            self.assertLessEqual(r["bytes"],4)
            self.assertFalse(any(c['start_cycle']<=r['start_cycle']<c["end_cycle"] for c in s.comms))
    def test_initial_load(self):
        s=self.sim(inp()|{"simulation.input_preloaded":False})
        self.assertEqual(s.comms[0]["payload_bytes"],64)
        self.assertEqual(s.comms[0]["receivers"],"-2")
        self.assertEqual(s.input.network[0]["start_cycle"],s.comms[0]["end_cycle"])
    def check_ports(self,z,bw):
        s=self.sim(ports(z,bw,1))
        seen=set()
        for r in s.zports.trace:
            k=(r["bank_id"],r["partition"],r["start_cycle"],r["kind"] if z=="Z2" else "")
            self.assertNotIn(k,seen)
            seen.add(k)
            self.assertLessEqual(r["bytes"],bw)
        self.assertEqual(sum(r["bytes"] for r in s.zports.trace if r["operation"]=="down_read"),1280)
        return s
    def test_z_single_port(self):
        self.check_ports("Z1",4)
    def test_z_1r1w(self):
        s=self.check_ports("Z2",4)
        z=s.zports
        self.assertTrue(z.reserve(0,"R",0,2,99999,"test",0))
        self.assertTrue(z.reserve(0,"W",0,2,99999,"test",0))
        self.assertFalse(z.reserve(0,"W",2,2,99999,"test",0))
    def test_z_partitioned_buffer(self):
        s=self.check_ports("Z3",2)
        self.assertEqual({e["partition"] for e in s.zports.trace},set(range(4)))
        self.assertEqual(s.result.metrics["z_partition_bytes"],10)
    def test_z_port_bandwidth(self):
        s=self.sim(ports("Z1",32),False,False)
        self.assertEqual(s.result.metrics['down_cycles_per_bank'],24576)
        self.assertEqual(s.result.metrics['down_operand_stall_cycles'],73728)
    def test_down_operand_dependency(self):
        s=self.sim(ports("Z1",4,1)|inp("I2",8,8,[0,1,2,3]))
        self.assertEqual(min(r["start_cycle"] for r in s.zports.trace if r["operation"]=="down_read"),
                         max(c["end_cycle"] for c in s.comms if c["operation"]=="all_gather"))
        for r in s.zports.trace:
            if r['operation']=='broadcast_read':
                self.assertGreaterEqual(r['start_cycle'],max(e['end_cycle'] for e in s.zports.trace
                    if e['operation']=='local_write' and e['tile_id']==r['tile_id']))
    def test_joint_v2_configuration(self):
        s=self.sim(BASE|inp("I2",128,256,0,0,True)|ports(),False)
        m=s.result.metrics
        self.assertEqual(m["input_network_payload_bytes"],1572864)
        self.assertEqual(m['total_cycles'],18517)
        self.assertEqual(m["useful_mac_operations"],4718592)
        self.assertEqual(m["total_buffer_bytes"],11392)
        self.assertEqual(m["total_storage_bytes"],11440)
    def test_balanced_and_stressed_sync(self):
        from experiments.run_v2 import FINAL
        r=self.sim(FINAL,False,False).result
        self.assertEqual(r.metrics['total_buffer_bytes'],23616)
        self.assertEqual(r.metrics['total_cycles'],18517)
        s=self.sim(FINAL|inp("I2",128,256,[0,16,32,64],17,True),False,False)
        self.assertEqual(s.result.metrics["input_wait_cycles"],s.result.metrics["input_barrier_wait_cycles"])
        self.assertEqual(s.result.metrics["input_operand_consumed_bytes"],6291456)

    def test_resource_accounting(self):
        for org in ("I0","I2","I3"):
            s=self.sim(BASE|inp(org)|ports(),False,False)
            m=s.result.metrics
            self.assertEqual(m["total_buffer_bytes"],m["total_input_storage_bytes"]+4*(32+1536+256))
            self.assertEqual(m["total_storage_bytes"],m['total_buffer_bytes']+48)
        self.assertEqual(m["total_buffer_bytes"],12416)
    def test_pareto_filtering(self):
        m=self.sim(ports()).result.metrics
        opts=[dict(status="PASS",metrics=m|e) for e in [{},{"total_cycles":m["total_cycles"]+1},
              {"total_cycles":m["total_cycles"]+1,"total_buffer_bytes":100}]]+[dict(status="INVALID")]
        self.assertEqual(frontier(opts),[opts[0],opts[2]])
    def test_deadlock_detection(self):
        with self.assertRaises(Deadlock):
            self.sim(inp()|{"buffer.activation_temp_bytes":4})
    def test_bad_parameters(self):
        for d in [inp("I2",3),ports("Z3",3),{"zport.read_ports":2},inp()|{"input.shared_capacity_bytes":12}]:
            with self.assertRaises(ValueError):
                self.sim(d)
