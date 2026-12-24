"""Cross-check the on-disk records of scripts/run_expert.sh with the counters."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys


def check(folder):
    entries=json.loads((folder/"summary.json").read_text())
    if isinstance(entries,dict):
        entries=[entries]
    records={s["experiment_id"]:s for s in entries}
    assert len(records)==len(entries)
    for key,s in records.items():
        c,m=s["config"],s["metrics"]
        h,i,n=c["model"]["hidden_size"],c["model"]["intermediate_size"],c["architecture"]["banks_per_expert"]
        assert s["status"]=="PASS" and not m["deadlock"]
        assert m["useful_mac_operations"]==3*h*i and m["weight_read_bytes"]==3*h*i*c["model"]["weight_bytes"]
        assert m["final_output_collection_bytes"]==h*c["model"]["output_bytes"]
        assert not m["buffer_reserved_bytes_at_end_per_bank"] and not m["buffer_allocated_bytes_at_end_per_bank"]
        assert m["total_cycles"]==m["zero_bus_cycles"]+m["exposed_communication_cycles"]
        assert 0 < m["mac_arithmetic_utilization"] <= m["mac_busy_ratio"] <= 1
        assert m["communication_busy_cycles"]<=m["total_cycles"]
        if c["mapping"]["layout"]=="A":
            assert m["reduction_adds"]==h*(n-1) and m["reduction_bytes"]==h*(n-1)*c["model"]["accumulation_bytes"]
        else:
            assert m["broadcast_bus_payload_bytes"]==i*c["model"]["activation_bytes"]
            assert m["intermediate_logical_communication_bytes"]==m["broadcast_bus_payload_bytes"]*(n-1)
    tabulated=set()
    for path in folder.glob("*.csv"):
        if path.name.endswith("_trace.csv"):
            continue
        with path.open() as f:
            for row in csv.DictReader(f):
                key=row["experiment_id"]
                assert key not in tabulated
                tabulated.add(key)
                assert all(row[k]==str(v) for k,v in records[key]["metrics"].items())
    if folder.name!="single_expert":
        assert tabulated==set(records)
    counts,work,traffic,duration=Counter(),Counter(),Counter(),Counter()
    last,live={},{}
    with (folder/"event_trace.csv").open() as f:
        for r in csv.DictReader(f):
            k=r["experiment_id"]
            counts[k]+=1
            start,end=int(r["start_cycle"]),int(r["end_cycle"])
            assert end-start==int(r["duration"])>0
            resource=(k,r["bank_id"],r["resource"],r["unit"])
            assert last.get(resource,0)<=start
            if r["resource"] in ("SiLU","MUL"):
                assert int(r["ready_cycle"])<=start
                last[resource]=start+records[k]["config"]["fau"][r["resource"].lower()+"_initiation_interval"]
            else:
                last[resource]=end
            work[k]+=int(r["useful_macs"] or 0)
    with (folder/"buffer_trace.csv").open() as f:
        for r in csv.DictReader(f):
            k=r["experiment_id"]
            amount=int(r["allocated_bytes"])
            assert amount==int(r["occupied_bytes"])+int(r["reserved_bytes"])
            assert min(int(r["occupied_bytes"]),int(r["reserved_bytes"]))>=0
            assert amount<=int(r["peak_allocated_bytes"])<=int(r["capacity_bytes"])
            live[k,r["bank_id"],r["buffer_name"]]=amount
    assert live and not any(live.values())
    with (folder/"communication_trace.csv").open() as f:
        for r in csv.DictReader(f):
            k=r["experiment_id"]
            assert int(r["ready_cycle"])<=int(r["start_cycle"])
            traffic[k]+=int(r["payload_bytes"])
            duration[k]+=int(r["duration"])
    assert len(counts)=={"single_expert":1,"ablation":7,"sensitivity":19}[folder.name]
    for k in counts:
        m=records[k]["metrics"]
        assert counts[k]==m["event_count"] and work[k]==m["useful_mac_operations"]
        assert traffic[k]==m["physical_bus_payload_bytes"] and duration[k]==m["communication_busy_cycles"]
    print(f"PASS {folder.name} | {len(entries)} configurations | {len(counts)} full traces | {sum(counts.values())} events")
    return len(entries)


if __name__=="__main__":
    root=Path(sys.argv[1])
    total=sum(check(root/d) for d in ("single_expert","ablation","sensitivity"))
    assert total==88
    assert len(list((root/"figures").glob("*.png")))==12
    print(f"PASS {total} simulations plus zero-bus reruns, 12 figures")
