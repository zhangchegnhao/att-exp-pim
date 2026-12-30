from validate import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
F=D/'figures';F.mkdir(exist_ok=True)
ink='#102f46';blue='#316aa5';green='#087c74';amber='#ab5c17';grey='#5c6d79'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aac2ce','font.size':11,'svg.fonttype':'none','pdf.fonttype':42})
def start(i,title,sub,diagram=False):
    global fig,ax,idx
    idx=i;fig=plt.figure(figsize=(11,6.2))
    fig.text(.055,.91,title,fontsize=21,weight='bold')
    fig.text(.055,.85,sub,fontsize=11,color=grey)
    fig.text(.94,.92,f'B0   /   {i:02}',ha='right',color=green,weight='bold')
    ax=fig.add_axes([.05,.13,.9,.66] if diagram else [.215,.18,.72,.6])
    if diagram:ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
def save(source):
    fig.text(.055,.042,source,fontsize=9,color=grey)
    for fmt in ['pdf','svg','png']:fig.savefig(F/f'figure_{idx:02}.{fmt}',dpi=175)
    plt.close(fig)
def box(x,y,s,w=.24,h=.145,c=ink):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.005,rounding_size=0.018',fc=c,ec='none'))
    ax.text(x,y,s,va='center',ha='center',color='white',weight='bold',fontsize=10)
def arrow(x,y,u,v):
    ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',color=grey,lw=1.6))
start(1,'Three candidate control paths','Architecture design   /   One system clock owner and one command timing backend per design',True)
for j,(name,s,p) in enumerate([('A   LLMSimulator','Module graph + scheduler','New offload hooks'),('B   SYS-EXP','Blocking event engine','Task + return adapters'),('C   AttAcc','Layer simulation','Replace trace boundary')]):
    x=.17+.33*j;c=green if j==1 else ink
    ax.text(x,.95,name,ha='center',weight='bold',color=c,fontsize=14)
    for k,label in enumerate([s,p+'\nATT / EXP PU','HBM3-PIM candidate']):
        y=.77-k*.32;box(x,y,label,.287,.17,c if k==0 else (blue if k==1 else grey))
        if k<2:arrow(x,y-.09,x,y-.23)
save('Design comparison   /   architecture_comparison.csv   /   B selected for bounded online diagnostics')
start(2,'Selected co-simulation architecture','Design B   /   Solid arrows show the tested local interfaces. Physical sharing remains open.',True)
box(.5,.88,'SYS-EXP event engine   /   global clock in ps',.53,c=green)
box(.145,.55,'MOCK_GPU\nMOCK_LINK');box(.5,.55,'ATT   /   S0 window');box(.855,.55,'EXP   /   ECG + L32')
for x in (.145,.5,.855):arrow(.5,.8,x,.64)
box(.145,.23,'Normal   /   RD callback',.26,c=blue);box(.5,.23,'MemoryRequest\nCAS probe + return',.26,c=blue);box(.855,.23,'IDRAM + local FIFO\nstream completion',.26,c=blue)
for x in (.145,.5,.855):arrow(x,.47,x,.31);arrow(x+.06,.31,x+.06,.47)
ax.text(.5,.03,'AttAcc Ramulator2   /   HBM3-PIM backend family   /   three separate state domains',ha='center',color=blue,weight='bold')
ax.text(.015,.88,'LLMSimulator\noperator reference only',ha='left',va='center',color=amber,fontsize=10)
save('prototype.py   /   Logical endpoints and synthetic links only. No common physical controller yet.')
z=read('attention_dependency_checks.json')['bank0_block0'];r=z['qk'];pu=read('clock_domain_config.json')['period_ps']['ATT_PU']
cmd=[json.loads(x) for x in open(D/'k4_reference_commands.jsonl') if json.loads(x)['id']==r['request_id']]
ck=read('clock_domain_config.json')['period_ps']['DRAM']
act,rd=[next(c['tick']*ck for c in cmd if c['command']==s) for s in ('ACT','RD')]
start(3,'A read from generation to consumption','First GQA key request   /   Bank 0, block 0   /   timestamps in ns',True)
for i,(name,ps) in enumerate([('Generate',r['arrival_time']),('Queue accepts',r['accept_ps']),('ACT  /  RD',rd),('Read callback',r['completion_ps']),('S0 data ready',r['ready_ps'])]):
    x=.1+i*.2;box(x,.65,name,.167,.17,green if i>=3 else ink)
    if i<4:arrow(x+.084,.65,x+.116,.65)
    ax.text(x,.435,f'{ps/1000:.3f}' if i!=2 else f'{act/1000:.3f}  /  {ps/1000:.3f}',ha='center',weight='bold',fontsize=11)
ax.text(.5,.16,f"Latch promotion at {z['qk_word']*pu/1000:.0f} ns    /    First QK issue at {z['QK_ISSUE']*pu/1000:.0f} ns",ha='center',fontsize=14,color=green)
save('k4_reference_memory.jsonl + commands + PU events   /   Diagnostic internal column timing proxy')
start(4,'Data readiness gates the first MAC','GQA bank 0   /   First QK window, isolated timing diagnostic   /   ns')
bars=[('Admission',r['arrival_time'],act,grey),('ACT to callback',act,r['completion_ps'],blue),('S0 delivery',r['completion_ps'],r['ready_ps'],green),('Before first word',z['QK_START']*pu,z['qk_word']*pu,amber),('First word ready',z['qk_word']*pu,(z['qk_word']+1)*pu,green),('First 8 MAC issues',z['QK_ISSUE']*pu,(z['QK_ISSUE']+8)*pu,ink)]
issues=sorted(json.loads(line)['cycle'] for line in open(D/'k4_reference_pu.jsonl') if '"QK_ISSUE"' in line and json.loads(line)['src']==0)[:8]
assert issues==list(range(issues[0],issues[0]+8))
for i,(s,a,b,c) in enumerate(bars):ax.barh(i,(b-a)/1000,left=a/1000,color=c,height=.5)
ax.set_yticks(range(len(bars)),[b[0] for b in bars]);ax.invert_yaxis();ax.set_xlim(250,410);ax.grid(axis='x',alpha=.15);ax.axvline(r['ready_ps']/1000,color=green,ls='--',lw=1)
save('Before first word = observed waiting interval, including alignment. Later gaps may include other dependencies.   /   attention_dependency_checks.json')
start(5,'Read latency under different address patterns','Stock DDR4-2400R   /   Mean first submission to callback, DRAM ticks   /   Different batch sizes')
a=rows('ramulator2_smoke_results.csv');a=[a[i] for i in [1,2,3,4,5,7]]
for i,row in enumerate(a):
    v=float(row['mean_latency_ticks']);ax.barh(i,v,color=green if i<2 else blue,height=.56)
    ax.text(v+3,i,f'{v:g}',va='center')
ax.set_yticks(range(6),[f"{r['case'].replace('_',' ')}   ({r['reads']})" for r in a]);ax.invert_yaxis();ax.set_xlim(0,223)
save('ramulator2_smoke_results.csv   /   Serial hit and conflict tests include the initial cold access. Queued patterns are separate diagnostics.')
start(6,'Legacy-mode equivalence','Native and adapter cycles match for every fixture   /   Log scale, local cycles only')
a=read('regression_results.json')['legacy'];vals=a['att']+a['exp']
for j,(key,c,m) in enumerate([('before_cycles',blue,'o'),('after_cycles',green,'x')]):
    ax.scatter([r[key] for r in vals],range(len(vals)),color=c,marker=m,s=100 if j==0 else 38,facecolors='none' if j==0 else green,label=['Original','Adapter'][j])
ax.set_xscale('log');ax.set_yticks(range(len(vals)),[r['mode']+'  KV='+str(r['k']) for r in a['att']]+[r['id']+'  EXP' for r in a['exp']]);ax.invert_yaxis();ax.legend(frameon=False,loc='upper right');ax.grid(axis='x',alpha=.16)
save('regression_results.json   /   Equality checked for cycle counts, read bytes and deterministic backend outputs.')
start(7,'Who owns each elapsed interval?','Accounting contract   /   Local counters can overlap. Only blocking boundaries advance system time.',True)
for j,(a,b,c) in enumerate([('Normal read','Native callback','System waits once'),('ATT compute + supply','Run with CAS returns','One inclusive span'),('EXP compute + supply','Die with local stream','One inclusive span'),('GPU and transport','Mock task or mock link','Control flow only'),('Inclusive GPU + DRAM','Duplicate memory claim','Rejected by ledger')]):
    y=.91-j*.2
    for x,s,color in zip([.157,.5,.843],[a,b,c],[ink,blue,amber if j==4 else green]):box(x,y,s,.29,.12,color)
    arrow(.31,y,.35,y);arrow(.65,y,.69,y)
save('latency_ownership_matrix.csv + latency_accounting_tests.json   /   No inferred subtraction of memory time')
start(8,'Integration readiness','B0 assessment   /   Conditional items remain limited to their stated diagnostic scope',True)
names=['Ramulator2','AttAcc','LLMSimulator','System selection','DRAM selection','Event interface','Read / write interface','ATT integration','EXP integration','Closed-loop supply','Persistent state','Shared resources','Accounting','Prototype','00B-1 modelling','Calibrated E2E']
for i,g in enumerate(read('integration_readiness.json')['gates']):
    x=.01+(i//8)*.505;y=.94-(i%8)*.123
    ax.text(x,y,names[i],va='center',fontsize=11)
    box(x+.35,y,g['status'].replace('_',' '),.21,.083,dict(GO=green,CONDITIONAL_GO=amber,NO_GO='#943a42')[g['status']])
save('integration_readiness.json   /   Highest complete level L3. Local L4 evidence only. No physical freeze.')
