from common2 import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
import subprocess
F=o/'figures';F.mkdir(exist_ok=True)
navy,blue,teal,rust,lilac,muted='#132f49','#2468a5','#03796f','#ac4b17','#7553a6','#49637b'
palette=[blue,teal,rust]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a6bbca','text.color':navy,'axes.labelcolor':navy,'xtick.color':muted,'ytick.color':navy})
def begin(i,title,sub,diagram=False):
    global fig,ax,ix
    ix=i;fig=plt.figure(figsize=(11.6,6.5));fig.text(.052,.902,title,weight='bold',fontsize=19)
    fig.text(.052,.837,sub,color=muted,fontsize=11.5);fig.text(.95,.91,f'02   /   {i:02d}',ha='right',weight='bold',color=teal)
    ax=fig.add_axes([.055,.144,.89,.62] if diagram else [.125,.2,.825,.55])
    if diagram:ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    else:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
def end(note):
    fig.text(.054,.049,note,fontsize=9.4,color=muted)
    for ext in ['png','pdf','svg']:fig.savefig(F/f'fig_{ix:02}.{ext}',dpi=155,metadata={"Creator":"SYS-EXP-00B-2"})
    plt.close(fig)
def box(x,y,w,h,txt,c=navy,fs=11):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.004,rounding_size=.012',fc=c,ec='none'))
    ax.text(x,y,txt,ha='center',va='center',color='white',fontsize=fs,weight='bold')
def arrow(x,y,u,v):ax.annotate('',(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=muted,lw=1.7))
def legend(n=3):ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=n,frameon=False,borderaxespad=0,fontsize=10)
def bar(labels,groups,ylabel,colors=palette):
    x=np.arange(len(labels));n=len(groups);width=.78/n
    for j,(name,vals) in enumerate(groups):
        a=ax.bar(x+width*(j-(n-1)/2),vals,width*.94,label=name,color=colors[j])
        ax.bar_label(a,fmt='%.2f' if max(vals)<100 else '%.0f',padding=3,fontsize=9)
    ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.margins(y=.18);legend()
os.environ['SOURCE_DATE_EPOCH']='1798329600'
plt.rcParams['svg.hashsalt']='SYS-EXP-00B-2'
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
def readcsv(n):return rows(o/(n+'.csv'))
def selection(n):return [x for x in readcsv(n) if x['case']=='K6' and x['scenario']=='reference']
allbud=readcsv('full_model_capacity_budget')
budget={x['kind']:x for x in selection('full_model_capacity_budget')}
gib=2**30
begin(1,'Six-stack heterogeneous HBM','Architecture B   /   Reference address domains and die ownership',True)
box(.5,.91,.94,.13,'GPU   ·   External fabric and shared bandwidth remain uncalibrated')
for st in range(6):
    x=.092+.163*st;arrow(x,.838,x,.733)
    box(x,.66,.139,.12,f'Stack {st}',muted)
    for i,k in enumerate(kinds):
        n=len({r['die_id'] for r in registry if r['stack_id']==st and r['kind']==k})
        box(x,.49-.172*i,.139,.14,f'{n} × {k}',palette[i],10)
end('stack_resource_registry.json    /    Each stack has 16 channels and 32 pseudo-channels. No joint timing run.')
begin(2,'Full-model weight placement','Decode pilot   /   Payload only, 2 bytes per element')
labels=['Hot experts\nNormal','Non-experts\nNormal','Cold experts\nEXP']
vals=[int(budget['ALL'][k+'_B'])/gib for k in ('HOT','NON_EXPERT','COLD')]
bars=ax.bar(labels,vals,color=[blue,lilac,rust],width=.6);ax.bar_label(bars,fmt='%.3f GiB',padding=5);ax.margins(y=.2)
end('full_model_capacity_budget.csv    /    Runtime space, page padding and directories are accounted separately.')
def grid(data,colors,labels,xlabel):
    ax.grid(False);ax.imshow(data,cmap=ListedColormap(colors),interpolation='nearest',aspect='auto')
    ax.set(xlabel=xlabel,ylabel='Layer ID')
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],loc='lower left',bbox_to_anchor=(0,1),ncol=8,frameon=False,fontsize=9)
begin(3,'Layer-wise hot and cold identities','Decode pilot   /   Each row contains 96 hot and 32 cold experts. Zero ties use ascending ID.')
a=np.zeros((48,128))
for x in readcsv('hot_cold_classification'):a[int(x['layer_id']),int(x['expert_id'])]=x['classification']=='COLD'
grid(a,[blue,rust],['Hot','Cold'],'Expert ID')
end('hot_cold_classification.csv    /    All 48 boundaries are tied. This sample cannot establish representative cold activity.')
begin(4,'Expert activation frequency','Decode pilot   /   512 choices per layer, pooled over 6,144 layer-specific experts')
v=[float(x['activation_frequency'])*100 for x in readcsv('expert_frequency_profile')]
x=np.arange(8);n=[v.count(0)]+[sum(lo<a<=hi for a in v) for lo,hi in zip([0,.2,.4,.8,1.6,3.2,6.4],[.2,.4,.8,1.6,3.2,6.4,100])]
b=ax.bar(x,n,color=[rust]+[blue]*7)
ax.set_xticks(x,['0','≤0.2','≤0.4','≤0.8','≤1.6','≤3.2','≤6.4','>6.4'])
ax.set(ylabel='Layer experts',xlabel='Share of layer selections (%)  ·  successive upper bounds');ax.bar_label(b,padding=3);ax.margins(y=.18)
end('expert_frequency_profile.csv    /    Zero means unobserved across 64 token steps. The held-out traces were excluded.')
begin(5,'Cold experts mapped to ECGs','Decode pilot   /   Each layer owns two slices. E3 receives zero counts for every cold identity.')
cold=readcsv('cold_expert_placement')
a=np.array([int(x['ecg_id']) for x in sorted(cold,key=lambda x:(int(x['layer_id']),int(x['expert_id'])))]).reshape(48,32)
grid(a,[blue,teal,rust,lilac],[f'ECG {i}' for i in range(4)],'Position in ascending cold ID order   ·   slice A (0–15) and slice B (16–31)')
ax.axvline(15.5,color='white',lw=3)
end('cold_expert_placement.csv    /    Four residents per ECG, six slots available. The separate W2 control is synthetic.')
begin(6,'Capacity by memory role','Reference   /   K6, batch 8, 2,048 input positions and 15 appends')
bar(kinds,[(label,[int(budget[k][v])/gib for k in kinds]) for label,v in [('Usable','usable_B'),('Allocated','allocated_B'),('Free','free_B')]],'GiB',[navy,teal,'#9cbbce'])
end('full_model_capacity_budget.csv    /    Allocated includes page padding. The reserved tail and descriptor SRAM are separate.')
begin(7,'Per-stack utilization','Reference   /   K6, local allocations divided by the usable capacity of each stack')
a=selection('per_stack_capacity_report');h=0
for label,key,c in zip(['Normal','ATT','EXP'],[['HOT_B','NON_EXPERT_B','WORKSPACE_B'],['KV_B'],['COLD_B']],palette):
    vals=np.array([sum(int(x[k]) for k in key)/int(x['usable_B'])*100 for x in a])
    ax.bar([x['uid'] for x in a],vals,bottom=h,color=c,label=label,width=.65);h+=vals
for i,x in enumerate(a):ax.text(i,h[i]+2,f"{float(x['utilization'])*100:.3f}%",ha='center',fontsize=10)
ax.set(ylabel='Usable capacity (%)',ylim=(0,100));legend()
end('per_stack_capacity_report.csv    /    Bar segments show payload. Labels include page padding.')
begin(8,'Bank occupancy across six stacks','Reference   /   K6, 6,144 banks in stack-local slice order')
a=selection('per_bank_capacity_report')
data=np.array([float(x['utilization'])*100 for x in a]).reshape(6,64,16).transpose(0,2,1).reshape(96,64)
ax.grid(False);im=ax.imshow(data,aspect='auto',interpolation='nearest',cmap='viridis',vmin=0,vmax=100)
ax.set_yticks(np.arange(6)*16+7.5,[f'S{i}' for i in range(6)])
for y in range(16,96,16):ax.axhline(y-.5,color='white',lw=1)
ax.set_xlabel('Local slice ID   ·   16 bank rows per stack');fig.colorbar(im,ax=ax,pad=.02,label='Allocated / usable (%)')
end('per_bank_capacity_report.csv    /    Only eight ATT banks per slice carry pages under the pinned GQA layout.')
begin(9,'Physical KV placement','Reference   /   K6, bank-local page reservations in one slice from each stack')
a=selection('att_bank_capacity_report')
data=np.array([int(x['allocated_B'])//page for x in a]).reshape(6,16,16)[:,0,:]
ax.grid(False);ax.imshow(data,aspect='auto',cmap='Blues',vmin=0,vmax=155,interpolation='nearest')
ax.set_xticks(range(16));ax.set_yticks(range(6),[f'S{i}' for i in range(6)])
ax.set_xlabel('Bank within first ATT slice   ·   cells show 16 KiB pages')
for (i,k),n in np.ndenumerate(data):ax.text(k,i,str(n),ha='center',va='center',color='white' if n else muted,fontsize=9)
end('att_bank_capacity_report.csv    /    Four isolated contexts per slice. The last block in each head is partially filled.')
begin(10,'Router fan-out and weighted join','SYNTHETIC mixed fixture   /   Static destinations and dependency edges only',True)
x=next(x for x in readcsv('routing_conservation_report') if x['source']=='SYNTHETIC_ON_PILOT' and int(x['cold'])==4)
box(.109,.5,.2,.24,'Token + hidden\nRouter Top-8')
for y,k,color,text in [(.76,'hot',blue,'GPU  /  Normal'),(.24,'cold',rust,'Exp-DRAM  /  ECG')]:
    arrow(.214,.5,.36,y);box(.50,y,.27,.23,text+'\n'+x[k]+' expert tasks',color);arrow(.64,y,.77,.5)
box(.878,.5,.2,.24,'Weighted join\n8 original weights',teal)
end('dispatch_witness.jsonl    /    Cross-stack transfers are blocked for timing. Prefill cold execution is unresolved.')
begin(11,'Capacity robustness with fixed identities','K6   /   Minimum unused bytes in a single bank of each memory role')
sc=['conservative','reference','optimistic']
a={x['scenario']:x for x in readcsv('placement_robustness_results') if x['case']=='K6'}
bar(sc,[(k,[int(a[n][k+'_min_free_B'])/2**20 for n in sc]) for k in kinds],'Minimum free MiB per bank')
end('placement_robustness_results.csv    /    EXP free bytes include residual space too small for a complete extra slot.')
sheet=Image.new('RGB',(3*540,4*310),'#e8eef3')
for i in range(11):
    path=Path(os.environ['T'])/f'proof{i}'
    subprocess.run(['/usr/bin/pdftoppm','-png','-singlefile','-scale-to','532',str(F/f'fig_{i+1:02}.pdf'),str(path)],check=True)
    with Image.open(path.with_suffix('.png')) as img:sheet.paste(img,(4+i%3*540,4+i//3*310))
sheet.save(F/'overview.png')
