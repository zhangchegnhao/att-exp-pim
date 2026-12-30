from base import *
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
    fig.text(.052,.837,sub,color=muted,fontsize=11.5);fig.text(.95,.91,f'1B   /   {i:02d}',ha='right',weight='bold',color=teal)
    ax=fig.add_axes([.055,.144,.89,.62] if diagram else [.125,.2,.825,.55])
    if diagram:ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    else:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
def end(note):
    fig.text(.054,.049,note,fontsize=9.4,color=muted)
    for ext in ['png','pdf','svg']:fig.savefig(F/f'fig_{ix:02}.{ext}',dpi=155)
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
a=load(o/'att_die_resource_model.json');e=load(o/'exp_die_resource_model.json')
begin(1,'A candidate stack with three memory roles','Architectural assumption   /   One 8-Hi stack, 64 logical slices, 1,024 banks',True)
box(.5,.91,.91,.135,'One HBM3-PIM device    /    16 channel controllers    /    32 pseudo-channels')
for col in range(4):
    x=.145+col*.237
    arrow(x,.835,x,.72)
    for row in range(2):
        die=row*4+col;t=prior['topology']['die_types'][die].split('_')[0]
        box(x,.615-row*.26,.215,.18,f'D{die}    {t}\n8 slices  ·  128 banks',palette[['NORMAL','ATT','EXP'].index(t)],10)
box(.5,.10,.91,.12,'Base logic    /    excluded from the eight memory dies',muted)
end('heterogeneous_hardware_baseline.yaml   /   Grouping depicts ownership only. TSV placement is unverified.')
for i,m,title,c in [(2,a,'Attention',teal),(3,e,'Expert',rust)]:
    begin(i,title+' resources across eight slices','Resource ledger   /   Candidate replication by physical scope, one die',True)
    for x in range(8):box(.065+.124*x,.9,.107,.12,'Slice '+str(x),c)
    arrow(.5,.835,.5,.73)
    box(.5,.65,.94,.13,'One slice    /    '+('S0 + query unicast + R0 + SRNU + 128 KiB descriptors' if i==2 else 'Four ECG queues + shared endpoint and inter-BG link'),navy)
    for k in range(4):
        x=.145+.237*k
        arrow(x,.58,x,.49)
        box(x,.4,.215,.16,(f'BG {k}    Softmax\n2 EXP units' if i==2 else f'ECG {k}    4 workers\n1 BG fabric'),c)
        for b in range(4):box(x+(b-1.5)*.052,.22,.043,.09,'B'+str(k*4+b),muted,9)
    box(.5,.055,.94,.09,(f"{m['PU']} PU    ·    2,048 multipliers    ·    32 shared Softmax groups" if i==2 else f"{m['ECG']} ECG    ·    {m['workers']} workers    ·    {m['lanes']:,} MAC lanes"),navy)
    end('Resource count only. Eight complete compute slices were exercised serially. Concurrent streams were tested separately.')
begin(4,'Resource scope determines replication','Derived counts   /   Per candidate die, logarithmic vertical scale')
ax.set_yscale('log');ax.set_ylim(1,15000)
bar(['Banks','Bank PUs','Softmax','SRNU','ECG','Workers','FP16 lanes'],[('ATT',[128,a['PU'],a['softmax'],a['SRNU'],np.nan,np.nan,2048]),('EXP',[128,e['PU'],np.nan,np.nan,e['ECG'],e['workers'],e['lanes']])],'Instances per die',[teal,rust])
end('ATT FP16 lanes are multipliers. EXP counts MAC lanes. Blank entries denote a function absent from that organization.')
area=[r for r in csvin(o/'area_uncertainty_budget.csv') if r['stress']=='baseline']
begin(5,'Space for logic comes from the array','Analytical cell equivalents   /   Reference scenario, fixed outline')
bottom=np.zeros(3);xx=np.arange(3)
for c,key in zip(['#bdd8ed',muted,rust,teal,lilac,'#d7a62a'],['Array','Fixed periphery','arithmetic','buffer','control','interconnect']):
    rr=[x for x in area if x['scenario']=='reference']
    vals=np.array([.55]+[.55-float(x['area']) for x in rr] if key=='Array' else [.45]*3 if key=='Fixed periphery' else [0]+[float(x[key]) for x in rr])*100
    ax.bar(xx,vals,.55,bottom=bottom,color=c,label=key);bottom+=vals
ax.set_xticks(xx,atypes);ax.set_ylabel('Fixed die area (%)');legend(6)
end('area_uncertainty_budget.csv   /   Includes buffer and routing proxies. No synthesized or measured die area.')
loss=load(o/'die_capacity_model.json')
begin(6,'Effective storage after row removal','Derived capacity   /   Fixed 2 GiB reference, before runtime reservations')
bar(atypes,[(n,[loss[n][d]['effective_B']/raw*2 for d in atypes]) for n in sc],'GiB per die')
end('capacity_loss_breakdown.csv   /   Logical address span remains unchanged. Allocation uses a smaller page-aligned range.')
begin(7,'Array fraction sets the cost of displacement','Sensitivity only   /   All additional logic displaces data cells, no spare area assumed')
for c,n in zip(palette,sc):
    eff=load(o/'hardware_scenarios.yaml')[n]['array_fraction'];x=np.linspace(0,15,300)
    ax.plot(x,np.ceil(x/100/eff*16384)/16384*100,color=c,label=n)
    for d,mark in [('ATT','o'),('EXP','s')]:
        r=loss[n][d];ax.scatter(r['added_fraction']*100,r['loss_ratio']*100,c=c,s=68,marker=mark,edgecolor='white',zorder=4)
ax.set_xlabel('Additional area (% of die)');ax.set_ylabel('Capacity lost (%)');legend()
end('Circle = ATT, square = EXP. The curve includes row rounding. Reclaiming existing circuitry has not been assumed.')
pu=csvin(o/'pu_closed_loop.csv')
for i,d in enumerate(atypes[1:],8):
    begin(i,d+' supply and operand demand','Cycle simulation and analytical demand   /   '+('One GQA slice and eight-way reuse' if i==8 else 'One four-worker ECG with fresh FP16 weights'))
    b=csvin(o/(d.lower()+'_bandwidth_budget.csv'))
    service=[float(x['observed_GBs']) for x in b if x['level']==('Slice' if i==8 else 'BG')]
    use=[float(x['GBs']) for x in pu if x['device']==d and x['config'] in sc]
    bar(sc,[('Continuous new-weight/KV demand',[32 if i==8 else 256]*3),('Stream window',service),('PU workload',use)],'GB/s')
    end('ATT demand assumes 16 banks × 16 B/ns ÷ 8. The measured task includes data dependencies and stalls.' if i==8 else 'EXP demand assumes four workers × 32 FP16 operands per ns. A 32 B transfer supplies only 16 operands.')
begin(10,'Eight slices under concurrent request pressure','Cycle simulation   /   Reference traffic window with refresh; separate vertical scales')
ax.remove()
for off,d in enumerate(atypes[1:]):
    ax=fig.add_axes([.10+off*.485,.21,.37,.50])
    b=[r for r in csvin(o/(d.lower()+'_bandwidth_budget.csv')) if r['scenario']=='reference']
    bars=ax.bar([x['level'] for x in b],[float(x['observed_GBs']) for x in b],color=palette[off+1],width=.65)
    ax.bar_label(bars,fmt='%.1f',padding=4);ax.margins(y=.21);ax.set_title(d+'   /   GB/s',loc='left',weight='bold')
end('Bank, BG, slice and die use 1, 4, 16 and 128 active banks. Rates measure payload over the full simulated stream.')
begin(11,'Shared commands and local column spacing','Cycle simulation   /   CA test with simultaneous commands and a separate EXP column test')
ax.remove()
for off,rows,key,labels,title in [(0,[r for r in csvin(o/'ca_timing_sensitivity.csv') if r['topology']=='candidate'],'elapsed_ps',['Joint','Split'],'Candidate CA  /  ns'),(1,[r for r in csvin(o/'local_column_timing_sensitivity.csv') if r['device']=='EXP' and r['config'] in ['legacy','II4','II6','BG4']],'GBs',['Hold','II 4','II 6','BG 4'],'EXP stream  /  GB/s')]:
    ax=fig.add_axes([.10+off*.48,.21,.37,.5]);bars=ax.bar(labels,[float(x[key])/(1 if off else 1000) for x in rows],color=palette[off],width=.55)
    ax.set_title(title,loc='left',weight='bold');ax.bar_label(bars,fmt='%.1f',padding=4);ax.margins(y=.22)
end('II is measured in HBM clock ticks. The short column test can end before refresh. Long windows are reported in Fig. 10.')
rows=[r for r in csvin(o/'system_capacity_feasibility.csv') if r['scenario']=='reference' and r['workspace']=='prompt_workspace']
N=np.arange(1,10)
begin(12,'Dedicated pools constrain total storage','Analytical capacity   /   Reference 4:2:2, finite prompt workspace and G4 slots')
bottom=np.zeros(len(N))
for k,c,label in [('normal_available_B',blue,'Normal'),('expert_available_B',rust,'EXP'),('sum_available_B',teal,'ATT')]:
    y=np.array([int(r[k])/2**30 for r in rows])
    if label=='ATT':y-=bottom
    ax.bar(N,y,bottom=bottom,color=c,label=label,width=.68);bottom+=y
ax.axhline(61064245248/2**30,ls='--',color=navy,label='Weights only')
ax.set_xlabel('Hypothetical stacks');ax.set_ylabel('Allocatable GiB');legend(4)
end('The dashed line excludes KV, workspace and fragmentation. Aggregate capacity alone does not establish a legal placement.')
begin(13,'The cold-expert interval opens at six stacks','Analytical allocation   /   Anonymous layer–expert pairs, no classification or speed ranking')
a1=np.array([int(r['cold_min']) for r in rows]);a2=np.array([int(r['cold_max']) for r in rows])
ax.plot(N,a1,'o-',color=blue,label='Minimum from Normal space');ax.plot(N,a2,'s-',color=rust,label='Maximum from ECG slots')
ax.fill_between(N,a1,a2,where=a1<=a2,color=teal,alpha=.22,label='Feasible interval')
ax.set_xlabel('Hypothetical stacks');ax.set_ylabel('Layer–expert pairs');legend()
end('cold_expert_capacity_interval.csv   /   Requires an aligned four-bank placement. No routing data were used.')
begin(14,'Evidence behind the hardware model','Scope of evidence   /   Model verification and physical validation remain separate',True)
for i,(label,grade,detail,c) in enumerate([
('Geometry and command timing','VERIFIED','IDRAM and address checks',teal),('Die-level resource counts','DERIVED','Source ledger × replication scope',blue),
('HBM3 organization','LITERATURE','Interface and density references',blue),('Die assignment and TSV','ASSUMPTION','No package wiring map',rust),
('Logic area and cell ratios','SENSITIVITY','Analytical gates and SRAM bits',rust),('Power and thermal limits','MISSING','No power calibration',muted),('End-to-end performance','BLOCKED','GPU, links and routing',navy)]):
    y=.93-i*.143;ax.text(.01,y,label,va='center',weight='bold');box(.5,y,.205,.106,grade,c,10);ax.text(.66,y,detail,va='center',fontsize=10)
end('No silicon measurements or RTL synthesis were used for the normalized area estimates.')
im=Image.new('RGB',(1100,7*315),'white')
for i,file in enumerate(sorted(F.glob('fig_*.pdf'))):
    dst=Path(os.environ['T'])/file.stem
    subprocess.run(['/usr/bin/pdftoppm','-singlefile','-scale-to','550','-png',str(file),str(dst)],check=True)
    im.paste(Image.open(dst.with_suffix('.png')),((i%2)*550,(i//2)*315))
im.save(F/'overview.png')

