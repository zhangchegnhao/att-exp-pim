"""Render a recorded campaign offline. No simulator calls or inferred performance data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, BLUE, TEAL, ORANGE, RED, INK = "#173957","#3777b4","#087f79","#df8b30","#b84d48","#172f44"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":"#bacbd6","axes.labelcolor":INK,
    "axes.titleweight":"bold","axes.titlepad":11,"text.color":INK,"xtick.color":INK,
    "ytick.color":INK,"xtick.major.size":0,"ytick.major.size":0,"legend.frameon":False,
    "grid.color":"#dbe5ed","axes.axisbelow":True,"axes.formatter.useoffset":False})

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def values(rows,key):
    return [int(r[key]) for r in rows]

def figure(title,sub,n=1,height=4.8):
    fig,axs=plt.subplots(1,n,figsize=(11.8,height),squeeze=False)
    fig.text(.055,.918,title,fontsize=17,weight="bold")
    fig.text(.055,.855,sub,fontsize=10,color="#425d73")
    fig.subplots_adjust(top=.72,bottom=.16,left=.10,right=.96,wspace=.32)
    for ax in axs[0]:
        ax.grid(axis="y")
    return (fig,*axs[0])

def bars(ax,labels,nums,title,unit,color=TEAL):
    rects=ax.bar(range(len(labels)),nums,color=color,width=.65)
    ax.set_xticks(range(len(labels)),labels)
    ax.set(title=title,ylabel=unit,ylim=(0,max(nums)*1.22 or 1))
    ax.bar_label(rects,labels=[f"{v:,}" for v in nums],padding=3,fontsize=9)

def line(ax,labels,nums,title,unit):
    ax.plot(range(len(nums)),nums,"o-",lw=2,color=BLUE)
    ax.set_xticks(range(len(nums)),labels)
    ax.set(title=title,ylabel=unit)
    ax.margins(y=.3,x=.1)
    for j,num in enumerate(nums):
        ax.annotate(f"{num:,}",(j,num),xytext=((-12 if j+1<len(nums) and nums[j+1]-num>(max(nums)-min(nums))*.35 else 0),9),textcoords="offset points",ha="center",fontsize=9)

def matrix(ax,rows,x,y,key,title,fmt,scale=1):
    xs,ys=[sorted(set(values(rows,k))) for k in (x,y)]
    data={(int(r[x]),int(r[y])):float(r[key])*scale for r in rows}
    chart=ax.imshow([[data[i,j] for i in xs] for j in ys],cmap="Blues",aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(xs)),xs)
    ax.set_yticks(range(len(ys)),ys)
    ax.set_title(title)
    for row,j in enumerate(ys):
        for col,i in enumerate(xs):
            v=data[i,j]
            ax.text(col,row,format(v,fmt),ha="center",va="center",fontsize=9,
                    color="white" if chart.norm(v)>.6 else INK)

def main(root):
    single=root/"single_expert"
    cfg=json.loads((single/"summary.json").read_text())
    c,m=cfg["config"],cfg["metrics"]
    events=read(single/"event_trace.csv")
    buf=read(single/"buffer_trace.csv")
    ab=read(root/"ablation/ablation_results.csv")
    def sweep(name):
        return read(root/"sensitivity"/(name+".csv"))
    dest=root/"figures"
    dest.mkdir(exist_ok=False)
    def save(fig,name):
        fig.savefig(dest/(name+".png"),dpi=160,bbox_inches="tight",pad_inches=.25)
        print(name)
        plt.close(fig)
    base=(f'Qwen3-30B-A3B   /   1 token   /   {c["architecture"]["banks_per_expert"]} banks'
          f'   /   {c["mac"]["lanes"]} lanes per bank   /   {c["interconnect"]["bandwidth_bytes_per_cycle"]} B/cycle BG')
    for zoom in (False,True):
        fig,ax=figure("First tile and the next Gate launch" if zoom else "Single-expert pipeline for one token",
                      base+"   /   Layout B, bank 0 + shared bus",height=5.4)
        colors={"Gate":NAVY,"Up":BLUE,"SiLU":TEAL,"MUL":ORANGE,"all_gather":RED,
                "Down":"#6752a4","output_collection":"#a45786"}
        labels=["Gate","SiLU","Up","MUL","All-gather","Down","Output"]
        ops=["Gate","SiLU","Up","MUL","all_gather","Down","output_collection"]
        first=next(e for e in events if e["operation"]=="all_gather")
        end=int(first["end_cycle"])+50 if zoom else m["total_cycles"]
        if zoom:
            ops,labels=ops[:5],labels[:5]
        for i,op in enumerate(ops):
            spans=[(int(e["start_cycle"]),int(e["duration"])) for e in events
                   if e["bank_id"] in ("0","-1") and e["operation"]==op and int(e["start_cycle"])<end]
            ax.broken_barh(spans,(i-.31,.62),facecolors=colors[op],edgecolors="white" if zoom else "none",linewidth=.35)
        ax.set_yticks(range(len(ops)),labels)
        ax.set(xlim=(0,end),ylim=(len(ops)-.45,-.55),xlabel="Elapsed time (cycles)")
        ax.grid(False)
        ax.grid(axis="x")
        if zoom:
            ax.set_xticks([0,32,256,512,768,1024])
            ax.text(int(first["start_cycle"])-15,4,f'{first["start_cycle"]} to {first["end_cycle"]} cycles',
                    ha="right",va="center",color=RED)
        else:
            for key in ("full_z_ready","total_cycles"):
                ax.axvline(m[key],ls="--",lw=1,color=INK)
                ax.text(m[key]-85,1.55,f'{m[key]:,}',ha="right",va="center",backgroundcolor="white")
        save(fig,"02_first_tile" if zoom else "01_pipeline")

    fig,a,b=figure("Where the cycles go",base+"   /   Layout B, preloaded input",2)
    bars(a,["Gate","Up","Down"],[m[k+"_cycles_per_bank"] for k in ("gate","up","down")],
         "MAC work per bank","Cycles",NAVY)
    bars(b,["MUL","All-gather","Output"],[m[y]-m[x] for x,y in
         [("gate_up_done","last_z_ready"),("last_z_ready","full_z_ready"),("down_done","total_cycles")]],
         "Non-overlapping tails","Elapsed cycles",[ORANGE,RED,TEAL])
    save(fig,"03_latency_breakdown")

    fig,a=figure("Ablation latency",base+"   /   Layout B, cumulative changes")
    names=["E0   Serial","E1   Async FAU","E2   Fusion","E3   Incremental","E4   Ping-pong"]
    line(a,names,values(ab[:5],"total_cycles"),"End-to-end time including output collection","Elapsed cycles")
    save(fig,"04_ablation")

    fig,a,b=figure("Traffic to the same FP32 endpoint",base+"   /   Preloaded input, 128 Down rows per bank per tile",2)
    for ax,key,title in [(a,"logical_communication_bytes","Logical deliveries"),(b,"physical_bus_payload_bytes","Physical bus payload")]:
        y=[int(r["final_output_collection_bytes"])/1024 for r in ab[-2:]]
        totals=[x/1024 for x in values(ab[-2:],key)]
        ax.bar(["A","B"],y,width=.5,color=BLUE,label="Output")
        rs=ax.bar(["A","B"],[v-w for v,w in zip(totals,y)],bottom=y,width=.5,color=TEAL,label="Reduction or gather")
        ax.bar_label(rs,labels=[f"{t:g}" for t in totals],padding=3)
        ax.set(title=title,ylabel="KiB per expert",xlabel="Layout",ylim=(0,max(totals)*1.22))
        ax.legend(loc="upper right",fontsize=9)
    save(fig,"05_layout_traffic")

    fig,a,b=figure("Activation storage over time",base+"   /   Layout B, bank 0",2)
    tmp=[r for r in buf if r["bank_id"]=="0" and r["buffer_name"]=="activation_temp"]
    cap=int(tmp[0]["capacity_bytes"])
    for ax,end,title in [(a,m["gate_up_done"],"Gate and Up phase"),(b,int(first["end_cycle"]),"First tile detail")]:
        for field,label,color in [("allocated_bytes","Occupied + reserved",ORANGE),("occupied_bytes","Occupied",TEAL)]:
            ax.step(values(tmp,"cycle"),values(tmp,field),where="post",label=label,color=color,lw=1.35)
        ax.axhline(cap,ls="--",lw=1,label="Capacity",color=NAVY)
        ax.set(xlim=(0,end),ylim=(-2,cap*1.1),title=title,xlabel="Elapsed cycles",ylabel="Bytes per bank")
        ax.legend(loc="upper center",ncol=3,fontsize=8,bbox_to_anchor=(.5,.9))
    save(fig,"06_activation_occupancy")

    fig,a,b=figure("Buffer demand and provisioning",base+"   /   E5 includes both layouts, BG scratch excluded",2)
    labels=["E0","E1","E2","E3","E4","A","B"]
    bars(a,labels,values(ab,"activation_temp_peak_bytes_per_bank"),"Peak live activations","Bytes per bank")
    bars(b,labels,values(ab,"total_buffer_budget_bytes_per_bank"),"Total configured storage","Bytes per bank",NAVY)
    save(fig,"07_buffer_peaks")

    rows=sweep("mac_bandwidth_sensitivity")
    fig,a,b=figure("MAC scaling under limited weight supply","Layout B   /   4 banks   /   FP16 weights   /   One MAC per lane per cycle",2,5.4)
    for ax,key,title,fmt,scale in [(a,"total_cycles","Elapsed cycles",",.0f",1),(b,"mac_arithmetic_utilization","Arithmetic utilization (%)",".1f",100)]:
        matrix(ax,rows,"weight_bandwidth_B_per_cycle","mac_lanes",key,title,fmt,scale)
        ax.set(xlabel="Weight supply per bank (B/cycle)",ylabel="Physical MAC lanes")
    save(fig,"08_mac_bandwidth")

    rows=sweep("fau_sensitivity")
    fig,a,b=figure("Scalar SiLU throughput and latency",base+"   /   Layout B, one SiLU per bank",2,5.4)
    for ax,key,title in [(a,"total_cycles","Elapsed cycles"),(b,"fau_wait_element_cycles","FAU queue wait (element-cycles)")]:
        matrix(ax,rows,"silu_initiation_interval","silu_latency_cycles",key,title,",.0f")
        ax.set(xlabel="Initiation interval (cycles)",ylabel="SiLU latency (cycles)")
    save(fig,"09_fau")

    for tile in (True,False):
        rows=sweep("tile_size_sensitivity" if tile else "all_gather_granularity")
        labels=values(rows,"tile_size" if tile else "tiles_per_all_gather")
        fig,a,b=figure("Gate and Up tile size" if tile else "All-gather granularity",
            base+("   /   One gather per tile" if tile else "   /   16 elements per tile"),2,5.1)
        line(a,labels,values(rows,"total_cycles"),"End-to-end latency","Elapsed cycles")
        if tile:
            bars(b,labels,values(rows,"activation_temp_peak_bytes_per_bank"),"Activation peak","Bytes per bank")
        else:
            bars(b,labels,values(rows,"communication_busy_cycles"),"Shared bus activity","Busy cycles")
        for ax in (a,b):
            ax.set_xlabel("Elements per local tile" if tile else "Tiles per gather")
        save(fig,"10_tile_size" if tile else "11_gather")

    fig,a,b=figure("Start skew and buffer pressure","Layout B   /   4 banks   /   64 lanes per bank   /   Each pressure case changes the default independently",2,5.3)
    rows=sweep("bank_skew_sensitivity")
    line(a,[r["bank_start_skew_cycles"].strip("[]").replace(", ", "/") for r in rows],
         [v-m["total_cycles"] for v in values(rows,"total_cycles")],"Delay vs. aligned banks","Extra elapsed cycles")
    a.set_xlabel("Bank start offsets (cycles)")
    pressure={r["experiment_id"]:r for r in sweep("buffer_pressure")}
    bars(b,["32 B temp","1 slot","1 B/cycle","II 96*"],
         [int(pressure[k]["buffer_stall_cycles"]) for k in ("activation32","single_output_buffer","slow_link","stress96")],
         "Backpressure across four banks","Stalled bank-cycles",RED)
    b.set_xlabel("* SiLU latency 64 cycles, 32 B temp")
    save(fig,"12_skew_pressure")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
