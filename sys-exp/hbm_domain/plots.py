from core import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from matplotlib.colors import ListedColormap
F=D/'figures';F.mkdir(exist_ok=True)
ink,blue,teal,orange,red,grey='#142f48','#2864a0','#087c74','#ad5918','#943d4c','#52697c'
colors=[blue,teal,orange]
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b8cad2','font.size':11,'svg.fonttype':'none','pdf.fonttype':42})
def beg(i,title,sub,diag=False):
    global fig,ax,idx
    idx=i;fig=plt.figure(figsize=(11,6.15))
    fig.text(.05,.908,title,fontsize=20,weight='bold');fig.text(.05,.845,sub,fontsize=11,color=grey)
    fig.text(.95,.917,f'1A   /   {i:02}',ha='right',color=teal,weight='bold')
    ax=fig.add_axes([.05,.13,.90,.66] if diag else [.205,.19,.72,.57])
    if diag:ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
def end(note):
    fig.text(.05,.044,note,fontsize=9,color=grey)
    for ext in ['pdf','svg','png']:fig.savefig(F/f'fig_{idx:02}.{ext}',dpi=175)
    plt.close(fig)
def box(x,y,s,w=.24,h=.12,c=ink):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.004,rounding_size=0.014',fc=c,ec='none'))
    ax.text(x,y,s,ha='center',va='center',weight='bold',fontsize=10,color='white')
def arrow(x,y,u,v):ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',lw=1.4,color=grey))
beg(1,'One resource domain for three memory ports','Architecture B    /    8-Hi candidate    /    Die assignment is an architectural assumption',True)
for j,name in enumerate(['Normal memory','ATT Run','EXP Die']):
    x=.15+j*.35;box(x,.91,name,c=colors[j]);arrow(x,.84,.5,.715)
box(.5,.64,'One HBM3-PIM IDRAM    /    16 channel controllers    /    shared refresh clock',.90)
for i in range(8):
    x=.14+i%4*.24;y=.39-i//4*.18
    box(x,y,f'D{i}    '+['Normal','ATT','EXP'][ty.index(cfg['die_types'][i])],.19,.11,colors[ty.index(cfg['die_types'][i])])
box(.5,.045,'Base logic   /   excluded from DRAM count',.90,.075,grey)
end('heterogeneous_stack_topology.yaml    /    Logical grouping only. Vertical order and usable capacity are unspecified.')
beg(2,'Channel, pseudo-channel and rank ownership','Architectural assumption    /    Each cell represents 4 bank groups × 4 banks, labelled by die ID')
a=np.array([route(i) for i in range(64)]).reshape(16,4).T
ax.imshow(np.vectorize(lambda x:ty.index(cfg['die_types'][int(x)]))(a),cmap=ListedColormap(colors),aspect='auto')
for (y,x),v in np.ndenumerate(a):ax.text(x,y,f'D{v}',ha='center',va='center',color='white')
ax.set_xticks(range(16));ax.set_xlabel('Channel');ax.set_yticks(range(4),['PC0 / rank 0','PC0 / rank 1','PC1 / rank 0','PC1 / rank 1'])
end('channel_die_mapping.csv    /    Blue = Normal, green = ATT, orange = EXP. A rank index alone does not identify a die.')
beg(3,'External and local paths','Controller extension    /    Local returns use no external RD, WR or DQ transfer',True)
for j,labels in enumerate([['Normal','ACT / PRE','RD or WR','DQ + TSV'],['ATT PU','ACT / PRE','Local column','S0 + buffer'],['EXP worker','ACT / PRE','Local column','L32 + FIFO']]):
    y=.84-.31*j
    for k,s in enumerate(labels):
        x=.123+k*.25;box(x,y,s,.196,.16,ink if k==1 else colors[j])
        if k<3:arrow(x+.103,y,x+.146,y)
end('command_resource_ownership.csv    /    All routes observe row readiness, bank exclusion and refresh.')
def span(i,title,sub,bars,foot):
    beg(i,title,sub)
    for j,(title,start,stop,col) in enumerate(bars):
        ax.barh(j,(stop-start)/1000,left=start/1000,height=.54,color=col)
        ax.scatter(stop/1000,j,color=col,s=20,zorder=4)
    ax.set_yticks(range(len(bars)),[x[0] for x in bars]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_xlabel('Simulated time (ns)');end(foot)
raw=[json.loads(x) for x in open(D/'logs/resource_requests.jsonl')]
bars=[]
for i,n in enumerate(['Normal','ATT','EXP']):
    r=next(x for x in raw if x['fixture']=='candidate' and x['case']==f'R0{i+1}' and x['tag']==i*10)
    bars+=[(n+'  /  wait',r['accepted_ps'],r['start_ps'],grey),(n+'  /  data',r['start_ps'],r['end_ps'],colors[i])]
span(4,'First return by access path','IDRAM diagnostic    /    Cold access, separate R01, R02 and R03 runs',bars,'logs/resource_requests.jsonl    /    The local path occupies its own port. These timings are not silicon measurements.')
v=read('att_dependency_validation.json')['first'];q=v['qk'];p=M['pu_ps']
span(5,'Key supply and first QK issue','ATT Run    /    GQA, bank 0, block 0    /    D02',[
 ('Bank wait',q['accepted_ps'],q['start_ps'],grey),('Local S0',q['start_ps'],q['end_ps'],teal),('Buffer ready',q['ready_ps'],ceil(q['ready_ps'],p)*p,orange),('Window to issue',ceil(q['ready_ps'],p)*p,v['QK_ISSUE']*p,grey),('First MAC',v['QK_ISSUE']*p,(v['QK_ISSUE']+1)*p,blue)],'att_dependency_validation.json    /    Window wait includes remaining words and PU dependencies.')
e=read('exp_dependency_validation.json');r=e['first']['Gate'];p=PARAM['pu_ps']
span(6,'First Gate fragment reaches the MAC','EXP Die    /    Balanced G4, L32, Layout B, E3    /    E01',[
 ('Input available',r['generated_ps'],r['accepted_ps'],orange),('Bank wait',r['accepted_ps'],r['start_ps'],grey),('L32 transfer',r['start_ps'],r['complete_ps'],teal),('FIFO ready',r['fifo_ps'],r['fifo_ps'],teal),('MAC beat',r['mac_ps'],r['mac_ps']+p,blue)],'exp_dependency_validation.json    /    Dots mark boundaries. Input broadcast completed before the first weight consumption.')
beg(7,'Command arbitration by fixture','Diagnostic counts    /    CA denials include contention within each port and two-tick ACT occupancy')
a=np.array([int(x['ca_denials']) for x in getcsv('cross_domain_resource_tests.csv')]).reshape(3,7)
ax.imshow(a,cmap='Blues',aspect='auto',vmin=0)
for (y,x),v in np.ndenumerate(a):ax.text(x,y,str(v),ha='center',va='center',color='white' if v>a.max()*.6 else ink,weight='bold')
ax.set_xticks(range(7),['N','A','E','N + A','N + E','A + E','N + A + E']);ax.set_yticks(range(3),['Isolated fixture','Shared fixture','Candidate map'])
end('cross_domain_resource_tests.csv   /   N = Normal, A = ATT, E = EXP. Isolated mixed requests reproduce all solo completion times.')
w,r=read('read_after_write_validation.json')['records'][:2]
span(8,'Recovery separates transfer from visibility','Version model    /    Same address, external WR then RD    /    C01 and C02',[
 ('Before WR',0,w['issue_ps'],grey),('Write latency',w['issue_ps'],w['start_ps'],blue),('Data burst',w['start_ps'],w['end_ps'],teal),('Recovery',w['end_ps'],w['visible_ps'],orange),('Visible v1',w['visible_ps'],w['visible_ps'],red),('Read to callback',r['issue_ps'],r['visible_ps'],blue)],'read_after_write_validation.json    /    Conservative simulation fence. No claim about observed hardware commit.')
beg(9,'One refresh history across tasks','Persistent candidate domain   /   Two token steps with MOCK_GPU and MOCK_LINK   /   Event boundaries')
ev=[json.loads(x) for x in open(D/'cross_token_resource_trace.jsonl')]
ax.plot(range(len(ev)),[e['refresh'] for e in ev],'-o',c=teal,ms=5)
for i,r in enumerate(ev):
    if r['op'] in ['Normal WR','Normal RD','ATT append + Run','EXP Die','VTB drain']:
        ax.annotate(r['op'].split()[0],(i,r['refresh']),xytext=(0,10),textcoords='offset points',ha='center',weight='bold')
ax.set_ylim(-100,max(x['refresh'] for x in ev)*1.19);ax.set_ylabel('Cumulative REFab commands');ax.set_xlabel('Task boundary index');ax.grid(axis='y',alpha=.2)
end('cross_token_resource_trace.jsonl    /    Counts include all 16 channels. Elapsed system time is not a performance result.')
beg(10,'Legacy-mode cycle equivalence','Unmodified original and adapter    /    Independent local clocks, logarithmic axis')
z=read('b0/regression_results.json')['legacy'];rows=z['att']+z['exp']
for k,c,m,s in [('before_cycles',blue,'o',92),('after_cycles',teal,'x',42)]:
    ax.scatter([r[k] for r in rows],range(len(rows)),s=s,color=c,marker=m,facecolors='none' if m=='o' else teal,label=k.split('_')[0])
ax.set_xscale('log');ax.invert_yaxis();ax.legend(frameon=False,loc='upper right');ax.set_yticks(range(len(rows)),[x['mode']+' KV='+str(x['k']) for x in z['att']]+[x['id']+' EXP' for x in z['exp']])
end('b0/regression_results.json    /    Exact cycle and read-byte equality for all nine fixtures.')
levels=read("integration_readiness_updated.json")["levels"]
beg(11,'Readiness from source to calibration','GO within software scope    /    Conditional gates require physical evidence',True)
for j,name in enumerate(['Source and interfaces','Original baselines','Offline trace replay','Dynamic requests','Closed-loop supply','Shared state','Performance calibration']):
    y=.92-.14*j
    ax.text(.02,y,'L'+str(j),weight='bold',va='center');ax.text(.10,y,name,va='center')
    box(.56,y,levels['L'+str(j)].replace('_',' '),.245,.09,teal if j<4 else orange if j<6 else red)
    ax.text(.73,y,'B0 regression' if j<4 else ['Local port assumptions','Candidate topology only','GPU and link gaps'][j-4],va='center')
end('integration_readiness_updated.json    /    The physical design remains unapproved.')
