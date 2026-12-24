"""Counters in bank-cycles are sums. Durations on the shared bus are wall cycles."""
from math import ceil
from .resources import resource_union_cycles
from .mapping import expert_counts


def summarize(s, states):
    mac = [e for e in s.events if e["resource"] == "MAC"]
    busy = sum(e.get("active_beats",e["duration"]) for e in mac)
    work = sum(e["useful_macs"] for e in mac)
    reads = sum(e["weight_bytes"] for e in mac)
    wall, n = s.now, s.n
    assert work == 3*s.h*s.i and reads == work*s.cfg.model["weight_bytes"]
    assert wall == max(c["end_cycle"] for c in s.comms if c["operation"] == "output_collection")
    assert sum(c["payload_bytes"] for c in s.comms if c["operation"]=="output_collection") == s.h*s.out

    def volume(op, field="payload_bytes"):
        return sum(c[field] for c in s.comms if c["operation"] == op)

    def last(op):
        return max(e["end_cycle"] for e in s.events if e["operation"] == op)

    def waits(reason):
        return sum(b.wait[reason] for b in s.banks)

    def peak(name, attr="peak_occupied"):
        return max(getattr(b.storage[name],attr) for b in s.banks)

    budget = sum(b.capacity for b in s.banks[0].storage.values())
    scratch = 0 if s.is_b else s.scratch.capacity
    ag = [c for c in s.comms if c["operation"] == "all_gather"]
    comm = sum(c["duration"] for c in s.comms)
    total_cap = n*wall
    stalled = waits("activation")+waits("output")
    # Per-buffer stalls are attributed to the storage blocking the next MAC issue.
    for b in s.banks:
        b.slot_wait["activation_temp"] = b.wait["activation"]
    assert sum(sum(b.slot_wait.values()) for b in s.banks) == stalled
    for buf in states:
        assert buf.available == buf.capacity
    for b in s.banks:
        assert not b.ready["MUL"] and not b.ready["SiLU"] and b.pending_up is None
        done = 0
        for e in mac:
            if e["bank_id"] == b.b:
                assert e["start_cycle"] >= done
                done = e["end_cycle"]
        assert done == max(e["end_cycle"] for e in mac if e["bank_id"] == b.b)
    assert all(a["end_cycle"] <= b["start_cycle"] for a,b in zip(s.comms,s.comms[1:]))
    assert all(e["start_cycle"] >= e.get("ready_cycle",0) for e in s.events+s.comms)
    metrics = dict(
        total_cycles=wall, gate_up_done=last("Up"), last_z_ready=last("MUL"),
        full_z_ready=last("all_gather") if ag else last("MUL"), down_done=last("Down"),
        mac_busy_cycles_all_banks=busy, mac_busy_ratio=busy/total_cap,
        mac_arithmetic_utilization=work/(s.peak*total_cap),
        lane_utilization_when_busy=work/(s.peak*busy),
        effective_macs_per_cycle=s.banks[0].weights.rate,
        useful_mac_operations=work, weight_read_bytes=reads,
        weight_capacity_bytes=reads, weight_capacity_per_bank_bytes=reads//n,
        weight_bandwidth_stall_cycles=sum(b.weights.penalty for b in s.banks),
        dependency_stall_cycles=waits("dependency"), shared_stall_cycles=waits("shared"),
        buffer_stall_cycles=stalled, activation_stall_cycles=waits("activation"),
        output_stall_cycles=waits("output"),
        critical_output_backpressure_cycles=max(b.wait["output"] for b in s.banks),
        mac_wait_cycles=stalled+waits("dependency")+waits("shared"),
        communication_busy_cycles=comm,total_communication_cycles=comm,
        bus_utilization=comm/wall, input_broadcast_bytes=volume("input_broadcast"),
        input_logical_bytes=volume("input_broadcast","logical_bytes"),
        intermediate_logical_communication_bytes=volume("all_gather","logical_bytes")+volume("reduction_input"),
        broadcast_bus_payload_bytes=volume("all_gather"),reduction_bytes=volume("reduction_input"),
        final_output_collection_bytes=volume("output_collection"),
        logical_communication_bytes=sum(c["logical_bytes"] for c in s.comms),
        physical_bus_payload_bytes=sum(c["payload_bytes"] for c in s.comms),
        all_gather_transactions=len(ag),gather_overhead_cycles=sum(c["overhead_cycles"] for c in ag),
        communication_transactions=len(s.comms), event_count=len(s.events),deadlock=False,
        reduction_adds=sum(e.get("useful_adds",0) for e in s.events),
        reducer_busy_cycles=sum(e["duration"] for e in s.events if e["resource"]=="Reducer"),
        activation_temp_peak_bytes_per_bank=peak("activation_temp"),
        activation_peak_including_reserved=peak("activation_temp","peak_allocated"),
        silu_result_peak_bytes_per_bank=max(b.s_peak for b in s.banks),
        input_peak_bytes_per_bank=0 if s.input.shared else peak("input"),
        output_peak_per_slot_bytes=max(buf.peak_occupied for b in s.banks for buf in b.outputs),
        output_peak_including_reserved_per_slot=max(buf.peak_allocated for b in s.banks for buf in b.outputs),
        bg_scratch_peak_bytes=0 if s.is_b else s.scratch.peak_occupied,
        z_buffer_peak_bytes_per_bank=peak("z"),
        total_buffer_budget_bytes_per_bank=budget, bg_scratch_bytes=scratch,
        group_buffer_budget_bytes=budget*n+scratch,
        buffer_allocated_bytes_at_end_per_bank=max(sum(v.occupied for v in b.storage.values()) for b in s.banks),
        buffer_reserved_bytes_at_end_per_bank=max(sum(v.reserved for v in b.storage.values()) for b in s.banks),
        ideal_gemv_cycles=sum(ceil(e["useful_macs"]/s.peak) for e in mac if e["bank_id"]==0),
    )
    for buf in states:
        label = f"bank{buf.bank_id}_{buf.name}" if buf.bank_id >= 0 else "bg_"+buf.name
        metrics[label+"_peak_occupied_bytes"] = buf.peak_occupied
        metrics[label+"_peak_allocated_bytes"] = buf.peak_allocated
        metrics[label+"_buffer_stall_cycles"] = s.banks[buf.bank_id].slot_wait[buf.name] if buf.bank_id>=0 else 0
    for op in ("Gate","Up","Down"):
        metrics[op.lower()+"_cycles_per_bank"] = sum(e["duration"] for e in mac if e["bank_id"]==0 and e["operation"]==op)
    fau_busy = capacity = wait = 0
    for op in ("SiLU","MUL"):
        ops = [e for e in s.events if e["resource"] == op]
        units = s.cfg.fau[op.lower()+"_units"]
        occupied = sum(resource_union_cycles([(e["start_cycle"],e["end_cycle"]) for e in ops
                         if e["unit"]==u and e["bank_id"]==b]) for b in s.ids for u in range(units))
        wait += sum(e["start_cycle"]-e["ready_cycle"] for e in ops)
        metrics[op.lower()+"_utilization"] = occupied/(units*total_cap)
        fau_busy += occupied
        capacity += units*total_cap
    metrics["fau_utilization"] = fau_busy/capacity
    metrics["fau_wait_element_cycles"] = wait
    metrics.update({"theoretical_"+k:v for k,v in expert_counts(s.h,s.i,n,s.tile_len[0]).items()})
    from .accounting import counters
    metrics.update(counters(s))
    metrics.update(s.input.metrics())
    metrics["mac_wait_cycles"]+=metrics["input_wait_cycles"]+waits("pause")
    metrics["artificial_pause_bank_cycles"]=waits("pause")
    metrics["group_buffer_budget_bytes"]+=metrics["shared_input_storage_bytes"]
    metrics.update(s.zports.metrics())
    metrics["last_z_ready"]+=int(not s.zports.ideal)
    if not s.is_b:
        metrics["full_z_ready"]=metrics["last_z_ready"]
    if not s.zports.ideal:
        metrics["exposed_communication_cycles_note"]="link overhead and BW limit removed, gather retains per-source port beats"
    metrics["input_chunk_read_width"]=min(s.input.width,s.input.cap)
    metrics["input_chunk_write_width"]=min(s.input.bw,s.input.cap)
    metrics["input_delivery_width_per_bank"]=min(s.input.width,s.input.bw) if s.input.shared and not s.input.cap else s.input.width
    metrics["bg_data_width_bits"]=s.cfg.interconnect["bandwidth_bytes_per_cycle"]*8
    metrics["total_buffer_bytes"]=metrics["group_buffer_budget_bytes"]
    metrics["all_bank_private_buffers"]=n*budget-metrics["local_chunk_storage_bytes"]
    metrics["bg_shared_buffer_bytes"]=scratch+metrics["shared_input_storage_bytes"]
    metrics["fp32_reducer_count"]=0 if s.is_b else s.cfg.reduction["adders"]
    metrics["communication_fifo_bytes"]=0  # direct acceptance, no data queue
    metrics["z_write_latch_bytes_per_bank"]=0 if s.zports.ideal else s.a
    metrics["explicit_register_bytes"]=n*(metrics["mac_result_latch_bytes_per_bank"]+
        metrics["fau_register_bytes_per_bank"]+metrics["z_write_latch_bytes_per_bank"])
    metrics["total_storage_bytes"]=metrics["total_buffer_bytes"]+metrics["explicit_register_bytes"]+metrics["communication_fifo_bytes"]
    metrics["latency_change_pct"]=100*(wall/18604-1)
    metrics["strict"]=wall*100<=18604*101
    metrics["balanced"]=wall*100<=18604*103
    metrics["relaxed"]=wall*100<=18604*105
    return metrics
