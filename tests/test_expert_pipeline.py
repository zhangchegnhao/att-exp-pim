from __future__ import annotations

import unittest
from pathlib import Path
from collections import Counter

import torch

from expert_sim import ExpertSimulator, load_config
from expert_sim.simulator import Deadlock
from expert_sim.mapping import make_mapping, tile_ranges
from functional.expert_validation import HIDDEN, INTERMEDIATE, layout_a, layout_b, swiglu


ROOT = Path(__file__).resolve().parents[1]


class ExpertPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / "configs/expert_pu.yaml")
        cls.base = ExpertSimulator(cls.cfg, experiment_id="test_default").run()

    def test_weight_mapping(self):
        maps = make_mapping(2048, 768, 4, "B")
        self.assertEqual(len(maps), 4)
        self.assertEqual(maps[0].gate_rows, (0, 192))
        self.assertEqual(maps[3].up_rows, (576, 768))
        self.assertEqual(maps[0].down_rows, (0, 512))
        self.assertEqual(maps[3].down_cols, (0, 768))

    def test_weight_capacity(self):
        self.assertEqual(self.base.metrics["weight_capacity_bytes"], 9 * 2**20)
        self.assertEqual(self.base.metrics["weight_capacity_per_bank_bytes"], 2_359_296)

    def test_total_mac_operations(self):
        self.assertEqual(self.base.metrics["useful_mac_operations"], 4_718_592)
        self.assertEqual(self.base.metrics["theoretical_macs_per_bank"], 1_179_648)

    def test_ideal_gemv_cycles(self):
        self.assertEqual(self.base.metrics["ideal_gemv_cycles"], 18_432)

    def test_first_tile_timing(self):
        trace = {(e["bank_id"],e["operation"],e["element_id"]):(e["start_cycle"],e["end_cycle"]) for e in self.base.events if e["tile_id"] == 0}
        self.assertEqual(trace[(0,"Gate",0)], (0,32))
        self.assertEqual(trace[(0,"SiLU",0)], (32,44))
        self.assertEqual(trace[(0,"Gate",15)], (480,512))
        self.assertEqual(trace[(0,"SiLU",15)], (512,524))
        self.assertEqual(trace[(0,"Up",0)], (512,544))
        self.assertEqual(trace[(0,"MUL",0)], (544,548))
        self.assertEqual(trace[(0,"Up",15)], (992,1024))
        self.assertEqual(trace[(0,"MUL",15)], (1024,1028))

    def test_full_pipeline_timing(self):
        m=self.base.metrics
        self.assertEqual(m["total_cycles"],18_604)
        self.assertEqual(m["useful_mac_operations"],4_718_592)
        self.assertEqual(m["final_output_collection_bytes"],8192)
        self.assertEqual(m["broadcast_bus_payload_bytes"],1536)
        self.assertEqual(m["intermediate_logical_communication_bytes"],4608)
        self.assertEqual(m["mac_busy_ratio"],18432/18604)

    def test_mac_resource_exclusivity(self):
        for bank in range(4):
            tasks=sorted((e["start_cycle"],e["end_cycle"]) for e in self.base.events if e["bank_id"]==bank and e["resource"]=="MAC")
            self.assertTrue(all(tasks[i][1] <= tasks[i+1][0] for i in range(len(tasks)-1)))

    def test_silu_initiation_interval(self):
        for bank in range(4):
            starts=sorted(e["start_cycle"] for e in self.base.events if e["bank_id"]==bank and e["resource"]=="SiLU")
            self.assertTrue(all(b-a >= 4 for a,b in zip(starts,starts[1:])))
            self.assertTrue(all(e["duration"]==12 for e in self.base.events if e["bank_id"]==bank and e["resource"]=="SiLU"))

    def test_mul_operand_dependency(self):
        by={(e["bank_id"],e["operation"],e["element_id"]):e for e in self.base.events if e["operation"] in ("SiLU","Up","MUL")}
        for bank in range(4):
            for elem in range(192):
                m=by[(bank,"MUL",elem)]
                self.assertGreaterEqual(m["start_cycle"],by[(bank,"SiLU",elem)]["end_cycle"])
                self.assertGreaterEqual(m["start_cycle"],by[(bank,"Up",elem)]["end_cycle"])

    def test_all_gather_readiness(self):
        for comm in (c for c in self.base.communication if c["operation"]=="all_gather"):
            tile=comm["tile_id"]
            stop=min((tile+1)*16,192)
            ready=max(e["end_cycle"] for e in self.base.events if e["operation"]=="MUL" and tile*16 <= e["element_id"] < stop)
            self.assertGreaterEqual(comm["start_cycle"],ready)

    def test_bg_bus_exclusivity(self):
        rows=sorted((r["start_cycle"],r["end_cycle"]) for r in self.base.communication)
        self.assertTrue(all(rows[i][1] <= rows[i+1][0] for i in range(len(rows)-1)))

    def test_buffer_capacity(self):
        self.assertEqual(self.base.metrics["activation_temp_peak_bytes_per_bank"],32)
        self.assertEqual(self.base.metrics["silu_result_peak_bytes_per_bank"],32)
        for row in self.base.buffers:
            self.assertGreaterEqual(row["occupied_bytes"],0)
            self.assertGreaterEqual(row["reserved_bytes"],0)
            self.assertLessEqual(row["occupied_bytes"]+row["reserved_bytes"],row["capacity_bytes"])

    def test_activation_temp_32_bytes_suffices(self):
        r=ExpertSimulator(self.cfg,overrides={"buffer.activation_temp_bytes":32}).run()
        self.assertEqual(r.metrics["total_cycles"],18_604)
        self.assertEqual(r.metrics["activation_temp_peak_bytes_per_bank"],32)

    def test_output_ping_pong(self):
        single=ExpertSimulator(self.cfg,overrides={"pipeline.output_ping_pong":False}).run()
        self.assertGreater(single.metrics["total_cycles"],self.base.metrics["total_cycles"])
        self.assertEqual(self.base.metrics["buffer_stall_cycles"],0)
        self.assertGreater(single.metrics["buffer_stall_cycles"],0)
        self.assertEqual(single.metrics["critical_output_backpressure_cycles"],432)

    def test_bank_execution_skew(self):
        r=ExpertSimulator(self.cfg,overrides={"simulation.bank_start_skew_cycles":[0,8,32,64]}).run()
        self.assertGreater(r.communication[0]["start_cycle"],self.base.communication[0]["start_cycle"])
        self.assertGreater(r.metrics["total_cycles"],self.base.metrics["total_cycles"])

    def test_reduction_correctness(self):
        r=ExpertSimulator(self.cfg,overrides={"mapping.layout":"A"}).run()
        self.assertEqual(r.metrics["reduction_bytes"],24*1024)
        self.assertEqual(r.metrics["final_output_collection_bytes"],8192)
        self.assertEqual(r.metrics["useful_mac_operations"],4_718_592)
        self.assertTrue(any(e["resource"]=="Reducer" for e in r.events))

    def test_reduction_numerical_reference(self):
        torch.manual_seed(22)
        x=torch.randn(HIDDEN)
        wg=torch.randn(INTERMEDIATE,HIDDEN)/HIDDEN**0.5
        wu=torch.randn(INTERMEDIATE,HIDDEN)/HIDDEN**0.5
        wd=torch.randn(HIDDEN,INTERMEDIATE)/INTERMEDIATE**0.5
        ref=swiglu(x,wg,wu,wd)
        actual=layout_a(x,wg,wu,wd)
        self.assertTrue(torch.allclose(ref,actual,rtol=2e-5,atol=2e-4))
        self.assertTrue(torch.allclose(ref,layout_b(x,wg,wu,wd),rtol=2e-5,atol=2e-4))

    def test_tail_tile_handling(self):
        cfg=load_config(ROOT/"configs/expert_pu.yaml")
        cfg.model.update(hidden_size=16,intermediate_size=20)
        cfg.architecture.update(banks_per_expert=4)
        cfg.mapping.update(gate_up_tile_size=3,down_output_tile_size=3)
        cfg.buffer.update(input_bytes=32,z_bytes=40,output_buffer_bytes_each=12,activation_temp_bytes=64)
        cfg.mac.update(lanes=4)
        cfg.validate()
        self.assertEqual(tile_ranges(5,3),[(0,3),(3,5)])
        r=ExpertSimulator(cfg).run()
        for bank in range(4):
            self.assertEqual(len([e for e in r.events if e["bank_id"]==bank and e["operation"]=="Gate"]),5)
            self.assertEqual(len([e for e in r.events if e["bank_id"]==bank and e["operation"]=="Down"]),4)
        self.assertFalse(r.metrics["deadlock"])

    def test_invalid_configuration(self):
        self.cfg.model["hidden_size"]=2047
        with self.assertRaises(ValueError):
            self.cfg.validate()
        self.cfg.model["hidden_size"]=2048
        self.cfg.validate()

    def test_deadlock_detection(self):
        with self.assertRaisesRegex(Deadlock, "deadlock"):
            ExpertSimulator(self.cfg,overrides={"buffer.activation_temp_bytes":30}).run()

    def test_each_output_element_is_produced_once(self):
        for bank in range(4):
            rows=[e["element_id"] for e in self.base.events if e["bank_id"]==bank and e["operation"]=="Down"]
            self.assertEqual(len(rows),512)
            self.assertEqual(sorted(rows),list(range(512)))

    def test_no_unfinished_buffer_reservations(self):
        self.assertEqual(self.base.metrics["buffer_reserved_bytes_at_end_per_bank"],0)
        self.assertEqual(self.base.metrics["buffer_allocated_bytes_at_end_per_bank"],0)


    def test_buffer_reservation(self):
        states = {}
        for r in self.base.buffers:
            states[r["bank_id"],r["buffer_name"]] = r["allocated_bytes"]
        self.assertFalse(any(states.values()))
        for name in ("z","activation_temp","output_0","output_1"):
            self.assertTrue(any(r["buffer_name"]==name and r["reserved_bytes"]>0 for r in self.base.buffers))
        self.assertEqual(len(states),20)

    def test_buffer_backpressure(self):
        for layout in ("A","B"):
            r = ExpertSimulator(self.cfg,overrides={"mapping.layout":layout,
                "interconnect.bandwidth_bytes_per_cycle":1}).run()
            self.assertGreater(r.metrics["output_stall_cycles"],0)
            self.assertEqual(r.metrics["buffer_allocated_bytes_at_end_per_bank"],0)
            for c in r.communication:
                if c["operation"]=="output_collection":
                    for e in r.events:
                        if e["bank_id"]==0 and e["operation"]=="Down" and e["tile_id"]==c["tile_id"]+2:
                            self.assertGreaterEqual(e["start_cycle"],c["end_cycle"])

    def test_exact_weight_and_output_coverage(self):
        for layout in ("A","B"):
            sim=ExpertSimulator(self.cfg,overrides={"model.hidden_size":16,"model.intermediate_size":20,
                "mapping.layout":layout,"mapping.gate_up_tile_size":3,"mapping.down_output_tile_size":3,
                "simulation.bank_start_skew_cycles":[0,1,3,9],"mac.lanes":3})
            r=sim.run()
            weights=Counter()
            for e in r.events:
                if e["resource"]=="MAC":
                    for col in range(e["col_start"],e["col_end"]):
                        weights[e["operation"],e["weight_row"],col]+=1
            self.assertEqual(weights,Counter((op,i,j) for op,m,n in
                [("Gate",20,16),("Up",20,16),("Down",16,20)] for i in range(m) for j in range(n)))
            self.assertFalse(sim.queue)
            dest=Counter()
            for c in r.communication:
                if c["operation"]=="output_collection":
                    lo,hi=sim.out_tiles[c["tile_id"]]
                    for b in map(int,c["sender"].split(",")):
                        dest.update(range(b*4+lo,b*4+hi))
                    self.assertEqual(c["payload_bytes"],(hi-lo)*4*(4 if layout=="B" else 1))
            self.assertEqual(dest,Counter(range(16)))
            self.assertEqual(r.metrics["reduction_adds"],48 if layout=="A" else 0)
            self.assertEqual(r.metrics["intermediate_logical_communication_bytes"],192 if layout=="A" else 120)

    def test_reduce_then_collect(self):
        r=ExpertSimulator(self.cfg,overrides={"mapping.layout":"A","reduction.adders":16,
                                             "reduction.latency_cycles":3}).run()
        for e in r.events:
            if e["resource"]!="Reducer":
                continue
            t=e["tile_id"]
            rx,tx=[c for c in r.communication if c["tile_id"]==t]
            self.assertEqual(e["duration"],30)
            self.assertEqual(rx["sender"],"1,2,3")
            self.assertEqual(tx["receivers"],"-1")
            self.assertGreaterEqual(e["start_cycle"],rx["end_cycle"])
            self.assertGreaterEqual(tx["start_cycle"],e["end_cycle"])
            self.assertGreaterEqual(rx["start_cycle"],max(d["end_cycle"] for d in r.events
                                    if d["operation"]=="Down" and d["tile_id"]==t))

    def test_preload_and_shared_path(self):
        r=ExpertSimulator(self.cfg,overrides={"simulation.input_preloaded":False,
                                             "simulation.independent_compute_communication":False}).run()
        self.assertEqual(r.metrics["input_broadcast_bytes"],4096)
        self.assertEqual(r.metrics["input_logical_bytes"],16384)
        self.assertEqual(self.base.metrics["input_broadcast_bytes"],0)
        for c in r.communication:
            self.assertTrue(all(e["end_cycle"]<=c["start_cycle"] or e["start_cycle"]>=c["end_cycle"]
                                for e in r.events if e["resource"]=="MAC"))
        self.assertEqual(r.metrics["exposed_communication_cycles"],r.metrics["communication_busy_cycles"])

    def test_serial_and_fusion(self):
        from experiments.run_ablation import cases
        for name,ov in cases():
            r=ExpertSimulator(self.cfg,overrides=ov).run()
            self.assertEqual(r.config["mapping"]["layout"],ov["mapping.layout"])
            self.assertEqual(r.metrics["final_output_collection_bytes"],8192)
            if name.startswith("E0"):
                times=[(min(e["start_cycle"] for e in r.events if e["operation"]==op),
                        max(e["end_cycle"] for e in r.events if e["operation"]==op))
                       for op in ("Gate","SiLU","Up","MUL","all_gather","Down")]
                self.assertTrue(all(a[1]<=b[0] for a,b in zip(times,times[1:])))
                self.assertEqual(r.metrics["activation_temp_peak_bytes_per_bank"],768)
            if name.startswith(("E0","E1")):
                self.assertEqual(r.metrics["theoretical_gate_up_tiles_per_bank"],1)

    def test_constrained_fau_and_weights(self):
        slow=ExpertSimulator(self.cfg,overrides={"fau.silu_initiation_interval":64,
                "buffer.activation_temp_bytes":32,"fau.silu_latency_cycles":64}).run()
        self.assertEqual(slow.metrics["activation_stall_cycles"],0)
        stressed=ExpertSimulator(self.cfg,overrides={"fau.silu_initiation_interval":96,
                "buffer.activation_temp_bytes":32,"fau.silu_latency_cycles":64}).run()
        self.assertGreater(stressed.metrics["activation_stall_cycles"],0)
        self.assertEqual(stressed.metrics["activation_peak_including_reserved"],32)
        self.assertTrue(any(row["event"]=="up_spill" for row in stressed.buffers))
        self.assertGreater(slow.metrics["fau_wait_element_cycles"],0)
        times=[e["start_cycle"] for e in slow.events if e["operation"]=="SiLU" and e["bank_id"]==0]
        self.assertTrue(all(b-a>=64 for a,b in zip(times,times[1:])))
        narrow=ExpertSimulator(self.cfg,overrides={"mac.macs_per_lane_per_cycle":2}).run()
        self.assertEqual(narrow.metrics["total_cycles"],18604)
        self.assertEqual(narrow.metrics["lane_utilization_when_busy"],0.5)
        self.assertGreater(narrow.metrics["weight_bandwidth_stall_cycles"],0)

    def test_grouped_tail_and_fau_units(self):
        r=ExpertSimulator(self.cfg,overrides={"mapping.gate_up_tile_size":15,
            "interconnect.all_gather_group_tiles":5,"fau.silu_units":2,
            "fau.silu_initiation_interval":64,"simulation.bank_start_skew_cycles":[0,3,17,37]}).run()
        g=[c for c in r.communication if c["operation"]=="all_gather"]
        self.assertEqual([c["payload_bytes"] for c in g],[600,600,336])
        for c in g:
            self.assertEqual(c["start_cycle"],max(e["end_cycle"] for e in r.events
                  if e["operation"]=="MUL" and c["tile_id"]<=e["tile_id"]<c["tile_id"]+5))
        for unit in (0,1):
            times=[e["start_cycle"] for e in r.events if e["operation"]=="SiLU"
                   and e["unit"]==unit and e["bank_id"]==0]
            self.assertTrue(times)
            self.assertTrue(all(b-a>=64 for a,b in zip(times,times[1:])))
        self.assertEqual(min(e["start_cycle"] for e in r.events if e["operation"]=="Down"),g[-1]["end_cycle"])

    def test_mixed_precision_trace_replay(self):
        # Replay logical MAC segments with FP16 operands and FP32 final collection.
        torch.manual_seed(12)
        x=torch.randn(16).half().float()
        weights={op:torch.randn(*shape).half().float() for op,shape in
                 [("Gate",(20,16)),("Up",(20,16)),("Down",(16,20))]}
        hp=lambda t:t.half().float()
        silu=lambda t:hp(torch.nn.functional.silu(t))
        z=hp(silu(hp(weights["Gate"]@x))*hp(weights["Up"]@x))
        ref=weights["Down"]@z
        for layout in ("A","B"):
            r=ExpertSimulator(self.cfg,overrides={"model.hidden_size":16,"model.intermediate_size":20,
                "mapping.layout":layout,"mapping.gate_up_tile_size":3,"mapping.down_output_tile_size":3,
                "mac.lanes":3}).run()
            values={}
            actual=torch.zeros(16)
            for e in sorted(r.events,key=lambda e:e["end_cycle"]):
                op,b,k=e["operation"],e["bank_id"],e["element_id"]
                i=b*5+k
                if op in ("Gate","Up"):
                    values[op,i]=hp(weights[op][e["weight_row"]]@x)
                elif op=="SiLU":
                    values[op,i]=silu(values["Gate",i])
                elif op=="MUL":
                    values[op,i]=hp(values["SiLU",i]*values["Up",i])
                elif op=="Down":
                    l,h,row=e["col_start"],e["col_end"],e["weight_row"]
                    actual[row]+=weights[op][row,l:h]@torch.stack([values["MUL",j] for j in range(l,h)])
            torch.testing.assert_close(actual,ref,rtol=2e-5,atol=2e-4)

    def test_reject_invalid_overrides(self):
        for key,value in [("buffer.z_bytes",1535),("buffer.output_buffer_bytes_each",511),
                          ("fau.mul_initiation_interval",0),("fau.silu_latency_cycles",-2),
                          ("mac.lanes",0),("interconnect.bandwidth_bytes_per_cycle",0),
                          ("memory.effective_weight_bandwidth_bytes_per_cycle",1),
                          ("simulation.bank_start_skew_cycles",[1]),("pipeline.streaming_down",True)]:
            with self.assertRaises(ValueError):
                ExpertSimulator(self.cfg,overrides={key:value})

    def test_default_milestones(self):
        self.assertEqual([self.base.metrics[k] for k in ("gate_up_done","last_z_ready","full_z_ready",
                         "down_done","total_cycles")],[12288,12292,12316,18460,18604])
        self.assertEqual(self.base.metrics["exposed_communication_cycles"],168)
        self.assertEqual(self.base.metrics["communication_busy_cycles"],864)
        self.assertEqual((self.base.communication[0]["start_cycle"],self.base.communication[0]["end_cycle"]),(1028,1052))
        for op,start,end in [("Gate",32,64),("SiLU",64,76)]:
            e=next(e for e in self.base.events if e["element_id"]==1 and e["operation"]==op)
            self.assertEqual((e["start_cycle"],e["end_cycle"]),(start,end))
        tile=[e for e in self.base.events if e["operation"]=="Gate" and e["tile_id"]==1]
        self.assertEqual((tile[0]["start_cycle"],tile[-1]["end_cycle"]),(1024,1536))


if __name__=="__main__":
    unittest.main()
