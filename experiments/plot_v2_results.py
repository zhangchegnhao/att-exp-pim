"""Offline plots, exclusively from the recorded V2 results."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

root=Path(sys.argv[1])
data=json.loads((root/'summary.json').read_text())
out=root/'figures'
out.mkdir(exist_ok=True)
rows={r['experiment_id']:r.get('metrics',{}) for r in data['runs']}
keys=data["candidates"]
colors=['#126c73','#d06936','#365b91','#946397','#547a33','#c33c53']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                    'axes.spines.left':False,'axes.edgecolor':'#b3c9d2','text.color':'#153951',
                    'axes.labelcolor':'#153951','axes.axisbelow':True,'legend.frameon':False,
                    'axes.prop_cycle':plt.cycler(color=colors),'axes.formatter.useoffset':False})
def start(title,sub,n=1):
    global fig
    fig,aa=plt.subplots(1,n,figsize=(11.5,5.2),squeeze=False)
    fig.subplots_adjust(top=.69,bottom=.18,left=.105,right=.967,wspace=.34)
    fig.text(.055,.90,title,fontsize=17,weight='bold')
    fig.text(.055,.833,'Qwen3 single expert  /  4 banks  /  '+sub,fontsize=10)
    for ax in aa[0]:
        ax.grid(axis='y',color='#dbe6eb')
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    return aa[0]
def save(name):
    fig.savefig(out/(name+'.png'),dpi=155,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)
    print(name)
def v(keys,k='total_cycles'):
    return [rows[x].get(k,float('nan')) for x in keys]
def line(ax,labels,series,x,y='Expert latency (cycles)'):
    for j,(label,values) in enumerate(series):
        ax.plot(range(len(labels)),values,marker=['o','s','^','x','d','+'][j],lw=1.7,label=label,
                ls=['-','--','-.',':','--','-.'][j])
    ax.set_xticks(range(len(labels)),labels)
    ax.set(xlabel=x,ylabel=y)
    ax.legend(ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.21))
def bars(ax,labels,nums,y):
    b=ax.bar(range(len(nums)),nums,width=.6,color=colors[0])
    ax.set_xticks(range(len(nums)),labels)
    ax.set_ylabel(y)
    ax.set_ylim(0,max(nums)*1.22)
    ax.bar_label(b,labels=[f'{i:,}' for i in nums],padding=4,fontsize=9)
a,b=start("Scalar FAU timing","Independent SiLU and MUL sweeps, V1 buffers",2)
for ax,op,L,I in [(a,'S',[12,32,64],[4,16,32,64]),(b,'M',[4,8,16,32],[1,4,8,16,32,64])]:
    line(ax,I,[(f'Latency {l}',v([f'{op}_{l}_{i}' for i in I])) for l in L],('SiLU' if op=='S' else 'MUL')+' II (cycles)')
save('01_fau')
a,=start('Activation capacity and forward progress','Low-rate FAU  /  empty cells indicate deadlock')
labels=[16,24,32,48,64,128]
a.grid(False)
for y,t in enumerate([4,8,16,32]):
    for x,cap in enumerate(labels):
        m=rows[f'T{t}_B{cap}']
        a.add_patch(plt.Rectangle((x-.49,y-.48),.98,.96,color='#d9efeb' if m else '#fbe1d6'))
        a.text(x,y,f"{m['total_cycles']:,}" if m else 'Deadlock',ha='center',va='center')
a.set(xlim=(-.5,5.5),ylim=(3.5,-.5),xlabel='Activation capacity per bank (B)',ylabel='Gate / Up tile (elements)')
a.set_xticks(range(6),labels)
a.set_yticks(range(4),[4,8,16,32])
fig.texts[-1].set_text('Qwen3 single expert  /  4 banks  /  elapsed cycles for feasible points')
save('02_activation')
a,b=start("Output granularity and physical slot capacity","BG 16 B/cycle  /  FP32 output",2)
for ax,k,y in [(a,'total_cycles','Expert latency (cycles)'),(b,'output_buffer_budget_bytes','Provisioned bytes per bank')]:
    line(ax,[16,32,64,128],[(f'{n} slot(s)',v([f'O{t}_{n}_16' for t in [16,32,64,128]],k)) for n in (1,2)],'Output rows per bank per tile',y)
save('03_output')
a,b=start('Input replication and broadcast','Aligned banks  /  I3 includes a 256 B FIFO per bank',2)
org=['I0','I1','I2','I3']
bars(a,org,v(org,'total_input_storage_bytes'),'Group input capacity (B)')
bars(b,org,v(org),'Expert latency (cycles)')
save('04_input')
a,=start('Finite broadcast bandwidth','I2  /  aligned requests  /  separate input path')
bw=[32,64,128,256,512]
line(a,bw,[(str(l)+' lanes',v([f'L{l}_W{w}' for w in bw])) for l in [16,32,64]],'Input network bandwidth (B/cycle)')
save('05_bandwidth')
a,b=start('Skew breaks address alignment','I2  /  shared 128 B/cycle  /  no dot barrier',2)
for ax,k,unit,scale in [(a,'input_broadcast_merge_ratio','Merged physical bytes (%)',100),(b,'total_cycles','Expert latency (cycles)',1)]:
    line(ax,['Aligned','0/8/16/24','0/16/32/64'],[(lab,[x*scale for x in v([f'I2_s{i}_p{p}' for i in range(3)],k)]) for p,lab in [(0,'Start skew'),(17,'Skew + pauses')]],'Bank offsets (cycles)',unit)
save('06_skew')
a,=start('Local input FIFO capacity','I3  /  128 B/cycle  /  one-cycle delivery')
caps=[64,128,256,512,1024]
line(a,caps,[(lab,v([f'C{c}_{j}' for c in caps])) for j,lab in [(0,'Aligned'),(1,'Skew + pauses')]],'FIFO bytes per bank')
save('07_chunk')
a,=start('Z supply to the Down array','2 tiles per gather  /  Z3 uses four striped slices  /  Z1 and Z2 overlap')
line(a,[16,32,64,128],[(z,v([f'Z{j}_{w}_2' for w in [16,32,64,128]])) for j,z in enumerate(['Ideal','Single R/W','1R1W','Four slices'])],'Bandwidth per port (B/cycle)')
save('08_zports')
a,=start('Group storage budget','Logical buffers only  /  registers reported separately')
ks=['V1',keys['performance'],keys['storage'],keys['balanced']]
labs=['V1','Performance','Storage','Balanced']
bottom=[0]*len(ks)
for label,k,mul in [('Input','total_input_storage_bytes',1),('Activation','activation_buffer_budget_bytes',4),('Z','z_buffer_capacity_bytes',4),('Output','output_buffer_budget_bytes',4)]:
    h=[mul*x for x in v(ks,k)]
    a.bar(labs,h,bottom=bottom,label=label,width=.55)
    bottom=[x+y for x,y in zip(bottom,h)]
a.set_ylim(0,max(bottom)*1.2)
for j,num in enumerate(bottom):a.text(j,num+450,f'{num:,}',ha='center')
a.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.2))
a.set_ylabel('Bytes per group')
save('09_buffers')
a,b=start('Joint ablation','A to E accumulate changes  /  F selects the balanced configuration',2)
ks=['V1']+['V2-'+x for x in 'ABCDEF']
for ax,k,unit in [(a,'total_cycles','Expert latency (cycles)'),(b,'total_buffer_bytes','Buffer bytes per group')]:
    ax.plot(['V1']+list('ABCDEF'),v(ks,k),'o-',lw=2)
    ax.set(xlabel='Design',ylabel=unit)
    ax.margins(y=.25)
    for j,num in enumerate(v(ks,k)):ax.annotate(f'{num:,}',(j,num),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
save('10_joint')
a,b=start('Layout comparison','Private inputs  /  same endpoint  /  FP32 collection',2)
for ax,w in [(a,16),(b,4)]:
    for layout,offset in [('A',-.16),('B',.16)]:
        yy=v([f'{layout}_I0_{w}_{style}' for style in ('payload','slots')])
        bb=ax.bar([0+offset,1+offset],yy,width=.3,label='Layout '+layout)
        ax.bar_label(bb,padding=3,fontsize=9)
    ax.set_xticks([0,1],['Equal payload','Equal slots'])
    ax.set_ylim(0,27000)
    ax.set(ylabel='Expert latency (cycles)',xlabel=f'BG bandwidth {w} B/cycle')
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.18))
save('11_layout')
a,b=start('Performance and storage trade-offs','63 designs  /  highlighted points are non-dominated in the full resource vector',2)
pool=[r['experiment_id'] for r in data['runs'] if r['group']=='design_pool']
for ax,limit in [(a,25000),(b,18600)]:
    for selected,label,col,mark in [(pool,'All designs','#9eb1bd','o'),(data['pareto'],'Pareto','#14756d','x'),(list(keys.values()),'Picks','#d06936','*')]:
        ax.scatter(v(selected,'total_buffer_bytes'),v(selected),color=col,s=85 if mark=='*' else 30,marker=mark,label=label)
    ax.set(ylim=(18465,limit),xlabel='Group buffer capacity (B)',ylabel='Expert latency (cycles)')
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.18),fontsize=8)
save('12_pareto')
