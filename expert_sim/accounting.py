"""Physical capacities, committed occupancy and issue-time reservations are distinct."""
from math import ceil
from collections import Counter

def counters(s):
    cfg=s.cfg
    f=cfg.fau
    per=s.banks[0]
    m={}
    for op in ("SiLU","MUL"):
        k=op.lower()
        m[k+"_latency"]=f[k+"_latency_cycles"]
        m[k+"_ii"]=f[k+"_initiation_interval"]
        m[k+"_queue_wait_cycles"]=sum(e["start_cycle"]-e["ready_cycle"] for e in s.events if e["operation"]==op)
        m[k+"_inflight_slots_per_bank"]=f[k+"_units"]*ceil(m[k+"_latency"]/m[k+"_ii"])
    temp=[b.temp for b in s.banks]
    committed=0
    for b in s.banks:
        changes=Counter()
        for slot in b.outputs:
            last=0
            for r in slot.trace:
                changes[r['cycle']]+=r['occupied_bytes']-last
                last=r['occupied_bytes']
        live=0
        for t in sorted(changes):
            live+=changes[t]
            committed=max(committed,live)
        assert live==0
    m.update(activation_buffer_budget_bytes=per.temp.capacity,
             activation_buffer_peak_bytes=max(b.peak_occupied for b in temp),
             activation_buffer_reserved_peak_bytes=max(r["reserved_bytes"] for b in temp for r in b.trace),
             activation_buffer_allocated_peak_bytes=max(b.peak_allocated for b in temp),
             mac_buffer_stall_cycles=sum(b.wait['activation']+b.wait['output'] for b in s.banks),
             output_buffer_budget_bytes=sum(buf.capacity for buf in per.outputs),
             output_buffer_peak_bytes=committed,
             output_transaction_count=sum(c['operation']=='output_collection' for c in s.comms),
             communication_setup_cycles=sum(c['overhead_cycles'] for c in s.comms),
             input_organization=cfg.input.get("organization","I0"),
             gate_tile=s.tile_len[0],output_tile=cfg.mapping["down_output_tile_size"],
             output_count=len(per.outputs),bg_bw=cfg.interconnect["bandwidth_bytes_per_cycle"],
             gather_group=cfg.interconnect["all_gather_group_tiles"],lanes=cfg.mac['lanes'],
             layout=cfg.mapping["layout"],mac_result_latch_bytes_per_bank=s.a,
             bypass_count=sum(r['event']=='mul_up_bypass' for b in temp for r in b.trace),
             fau_register_bytes_per_bank=s.a*(m['silu_inflight_slots_per_bank']+2*m['mul_inflight_slots_per_bank']))
    return m
