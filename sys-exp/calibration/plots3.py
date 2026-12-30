from base3 import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
import subprocess
F=h/'figures';F.mkdir(exist_ok=True)
navy,blue,teal,rust,lilac,muted='#132f49','#2468a5','#03796f','#ac4b17','#7553a6','#49637b'
palette=[blue,teal,rust]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a6bbca','text.color':navy,'axes.labelcolor':navy,'xtick.color':muted,'ytick.color':navy})
def begin(i,title,sub,diagram=False):
    global fig,ax,ix
    ix=i;fig=plt.figure(figsize=(11.6,6.5));fig.text(.052,.902,title,weight='bold',fontsize=19)
    fig.text(.052,.837,sub,color=muted,fontsize=11.5);fig.text(.95,.91,f'03   /   {i:02d}',ha='right',weight='bold',color=teal)
    ax=fig.add_axes([.055,.144,.89,.62] if diagram else [.125,.2,.825,.55])
    if diagram:ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    else:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
def end(note):
    fig.text(.054,.049,note,fontsize=9.4,color=muted)
    for ext in ['png','pdf','svg']:fig.savefig(F/f'fig_{ix:02}.{ext}',dpi=155,metadata={"Creator":"SYS-EXP-00B-3"})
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
plt.rcParams['svg.hashsalt']='SYS-EXP-00B-3'
def loadcsv(f):return rows(h/(f+'.csv'))
pts=loadcsv('gpu_operator_benchmark_matrix');meas=loadcsv('gpu_operator_measurements')
assert all(r['measurement_status']=='BLOCKED' for r in meas)
begin(1,'GPU operator execution contract','Architecture B   /   One time owner per operation',True)
for x,t,col in [(.15,'Shape + dtype\nPhase + implementation',blue),(.5,'Reviewed GPU table\nMode A',teal),(.85,'EventEngine\nDependency span',navy)]:box(x,.72,.275,.23,t,col)
arrow(.29,.72,.355,.72);arrow(.64,.72,.702,.72)
box(.5,.31,.38,.20,'No matching capture   /   BLOCKED',rust)
arrow(.5,.60,.5,.43)
end('GPU table empty. No default duration, host fallback or second HBM charge.')
def blocked(i,title,sub,labels,vals,axis):
    begin(i,title,sub)
    bars=ax.bar(range(len(labels)),vals,width=.62,color=blue)
    ax.set_xticks(range(len(labels)),labels);ax.set_ylabel(axis);ax.margins(y=.22);ax.bar_label(bars,padding=4)
    end('BLOCKED   /   No CUDA device. Bars show planned shape coverage only. Latency is unknown.')
basic=[r for r in pts if r['group']=='basic']
labels=['B1','B4','B8']
blocked(2,'Operator latency by input size   /   unavailable','Planned basic operator rows across batches and precisions',['Decode · 1','Prefill · 512','Prefill · 2,048'],[sum(int(x['sequence_length'])==n for x in basic) for n in [1,512,2048]],'Planned points')
begin(3,'Hot expert latency   /   unavailable','Scalar token-count coverage for an individual SwiGLU expert')
for i,phase in enumerate(['Decode','Prefill']):
    for split,col in [('train',blue),('holdout',rust)]:
        n=[int(r['expert_token_count']) for r in pts if r['operator_name']=='HotExpert' and r['phase']==phase and r['split']==split and r['dtype']=='FP16']
        ax.scatter(n,[i]*len(n),s=64,c=col,label=split if i==0 else None)
ax.set_xscale('log',base=2);ax.set_yticks([0,1],['Decode','Prefill']);ax.set_ylim(-.45,1.45)
ax.set_xticks([1,4,16,64,256,1024,4096,16384],['1','4','16','64','256','1,024','4,096','16,384'])
ax.set_xlabel('Tokens per expert');legend(2)
end('BLOCKED   /   Both precisions use the same grid. No time axis or estimated latency.')
blocked(4,'Prefill attention latency   /   unavailable','SDPA, four diagnostic components and KV export, both precisions',['512','2,048'],[sum(x['group']=='attention' and x['sequence_length']==str(n) for x in pts) for n in [512,2048]],'Planned points')
begin(5,'Prediction versus measurement   /   unavailable','Model validation   /   No admissible paired observations',True)
for i,(m,title,status) in enumerate([('A','Exact lookup','0 training rows'),('B','Interpolation','No brackets'),('C','LLMSimulator','No fitted rates'),('D','Analytical','Features only')]):
    x=.13+.245*i;box(x,.68,.214,.23,m+'\n'+title,blue);box(x,.32,.214,.17,status,muted,10)
end('No matched hardware measurements. Aggregate historical latency is outside the operator boundary.')
validation=loadcsv('gpu_model_validation')
blocked(6,'Model error distribution   /   unavailable','Independent holdout cases awaiting measurement',['B · interpolation','C · linear features'],[sum(x['model']==k for x in validation) for k in 'BC'],'Pending comparisons')
begin(7,'GPU and PIM communication paths','Endpoint payloads   /   FP16 inputs, FP32 returns, no implicit conversion',True)
box(.135,.52,.22,.42,'GPU\nMode A',navy)
for y,t,a,b,col in [(.82,'Normal','A   /   Port 0 probe','',blue),(.5,'ATT','B   /   Q + K + V    10 KiB','C   /   Result    16 KiB',teal),(.18,'EXP','D   /   Task    4 KiB','E   /   Result    8 KiB',rust)]:
    box(.86,y,.22,.20,t,col)
    arrow(.26,y,.74,y);ax.text(.5,y+.045,a,ha='center',fontsize=10)
    if b:arrow(.74,y-.04,.26,y-.04);ax.text(.5,y-.105,b,ha='center',fontsize=10)
end('B–E are candidate channels. F, a direct GPU read of EXP weights, is denied by the Normal port.')
begin(8,'Message service time by payload','SENSITIVITY ONLY   /   Serialized B path, no competing traffic, one header burst')
for sc,col in zip(['conservative','reference','optimistic'],[rust,blue,teal]):
    r=[x for x in loadcsv('communication_latency_sensitivity') if x['scenario']==sc and x['path']=='B']
    ax.plot([int(x['logical_B']) for x in r],[int(x['finish_ps'])/1000 for x in r],marker='o',color=col,label=sc)
ax.set(xscale='log',yscale='log',xlabel='Payload (B)',ylabel='Candidate service (ns)');legend()
end('Derived from a 32 B burst, 769 ps clock and explicit scenario multipliers. No hardware calibration.')
begin(9,'Six-stack communication resources','One finite shared GPU queue   /   Stack-local controllers and PC buses',True)
box(.5,.85,.92,.18,'GPU.shared   ·   8 outstanding descriptors   ·   one serialized service',navy)
for i,st in enumerate(get('multi_stack_resource_map.json')['stacks'].values()):
    x=.093+i*.163;arrow(x,.75,x,.58)
    box(x,.45,.145,.24,f"Stack {i}\n{len(st['controller_id'])} controllers",blue,10)
    box(x,.17,.145,.15,f"{len(st['data_bus_id'])} PC buses",teal,9)
end('Diagnostic queue depth 4 per channel. Full GPU, DRAM and PIM co-execution remains unvalidated.')
begin(10,'Cold expert execution in Prefill','Two candidate paths   /   Neither is admitted for production timing',True)
for y,l,t,r,col in [(.72,'P1   /   GPU','6 of 6 Normal-port reads denied','BLOCKED',rust),(.31,'P2   /   EXP','2 synthetic tokens, 16 jobs','Candidate only',teal)]:
    box(.13,y,.22,.23,l,col);arrow(.25,y,.31,y);box(.5,y,.36,.23,t,navy,10);arrow(.69,y,.75,y);box(.87,y,.22,.23,r,col,10)
end('P2 requires a verified ingress queue, end-to-end credits, real routing and transport completion.')
begin(11,'Workspace lifetime by blocking stage','K6 Prefill   /   Logical and reserved bytes under the declared tensor envelope')
r=[x for x in loadcsv('runtime_memory_peak_report') if x['case']=='K6_Prefill']
for name,k,col in [('Live tensors','logical_live_B',teal),('Pinned pool + live scratch','retained_plus_scratch_B',blue)]:
    ax.plot([float(x[k])/2**30 for x in r],marker='o',lw=2,label=name,color=col)
ax.set_xticks(range(10),[x['stage'] for x in r],fontsize=9);ax.set_ylabel('GiB');legend()
end('Excludes unknown library scratch and CUDA allocator overhead. Physical scratch placement also includes fragmentation.')
begin(12,'Updated Normal capacity budget','K6 Prefill   /   Additional workspace versus remaining allocatable space')
r=get('updated_capacity_validation.json')
vals=[r['original_free_B'],next(x for x in r['cases'] if x['case']=='K6_Prefill')['additional_B'],r['full_logits_negative']['additional_B']]
bars=ax.bar(['Available','Base scratch','All-position logits case'],np.array(vals)/2**30,color=[blue,teal,rust],width=.55)
ax.set_ylabel('GiB');ax.bar_label(bars,fmt='%.3f',padding=4);ax.margins(y=.18)
end('Conditional analytical budget. The all-position logits stress case exceeds capacity. No measured GPU peak.')
begin(13,'Latency ownership','A single service interval per owner   /   Queue waits follow event dependencies',True)
for i,(l,r) in enumerate([('GPU Mode A','Operator span including device memory'),('ATT / EXP','Closed-loop service, FIFO waits and local fabric'),('DRAM','Completions drive PU state, no second charge'),('Link','Setup, aligned transfer, completion and sync'),('EventEngine','Resource availability and dependency ordering')]):
    y=.9-i*.2;box(.18,y,.31,.155,l,blue,11);box(.667,y,.62,.155,r,navy,11)
end('GPU request-level contention is outside Mode A. The subtract-and-replace approximation is disabled.')
begin(14,'Integration readiness','The 15 admission decisions are independent of the functional test count',True)
g=get('integration_readiness_updated.json')['status']
names=['GPU reference','GPU measurement','GPU latency model','Independent validation','LLMSimulator reuse','Normal path','ATT path','EXP path','Multi-stack API','Joint timing','Prefill cold execution','Workspace capacity','Accounting','00B-4 preparation','Formal performance']
assert len(g)==len(names)
for i,(name,status) in enumerate(zip(names,g.values())):
    box(.166+.333*(i%3),.9-.2*(i//3),.31,.16,name+'\n'+status,dict(GO=teal,CONDITIONAL_GO=blue,NO_GO=rust)[status],9.5)
end('Conditional scope is specified in integration_readiness_updated.json. No subsequent stage has started.')
sheet=Image.new('RGB',(480*3,277*5),'#e8eef3')
for i in range(14):
    path=v/f'proof{i}'
    subprocess.run(['/usr/bin/pdftoppm','-png','-singlefile','-scale-to','474',str(F/f'fig_{i+1:02}.pdf'),str(path)],check=True)
    with Image.open(path.with_suffix('.png')) as img:sheet.paste(img,(3+i%3*480,4+i//3*277))
sheet.save(F/'overview.png')
