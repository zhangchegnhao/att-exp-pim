from cutil import *
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import subprocess
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'SYS-00C','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cad6dc','font.size':11,'text.color':'#163149','xtick.color':'#476078','ytick.color':'#476078'})
ink,blue,green,rust,light='#163149','#356bad','#008679','#b94e37','#eff4f7'
dest=Q/'figures';dest.mkdir(exist_ok=True)
def data(k):return rows(Q/(k+'.csv'))
def new(i,title,sub,left=.13):
 global fig,ax,base
 base=dest/f'{i:02}'
 fig=plt.figure(figsize=(11.5,6.2))
 fig.text(.06,.91,title,fontsize=19,weight='bold');fig.text(.06,.845,sub,fontsize=11,color='#50687d')
 fig.text(.946,.92,'SYS 00C     /     %02d'%i,ha='right',color=green,weight='bold')
 ax=fig.add_axes([left,.20,.94-left,.55]);ax.set_axisbelow(True)
def end(note):
 fig.text(.06,.061,note,fontsize=10,color='#516a81')
 for fmt in ['pdf','png','svg']:
  fig.savefig(str(base)+'.'+fmt,dpi=155,metadata={'CreationDate':None} if fmt=='pdf' else {'Date':None} if fmt=='svg' else {})
 plt.close(fig)
def node(x,y,w,h,s,c=ink,fs=11):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=.014',facecolor=light,edgecolor=c,lw=1.3))
 ax.text(x+w/2,y+h/2,s,ha='center',va='center',color=c,weight='bold',fontsize=fs)
def arrow(x,y,u,v):
 ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',lw=1.4,color=ink))
def flow(i,title,sub,items,n,note):
 new(i,title,sub,.06);ax.axis('off');m=len(items)//n;w=1/n-.053;h=.63/m
 for a,s in enumerate(items):
  r,c=divmod(a,n);x=.025+(n-1-c if r%2 else c)/n;y=1-(r+.8)/m
  node(x,y,w,h,s,[blue,green,ink][r%3],10)
  if c:arrow(x+w+.046 if r%2 else x-.046,y+h/2,x+w+.006 if r%2 else x-.006,y+h/2)
  elif r:arrow(x+w/2,y+1/m-.005,x+w/2,y+h+.005)
 end(note)
new(1,'One EventEngine advances six persistent stacks','Architecture B    /    serialized stages    /    independent controller state in each native domain',.06);ax.axis('off')
node(.08,.76,.84,.2,'SYS-EXP EventEngine    /    global time in ps    /    one shared GPU port',ink)
for st in range(6):
 x=.01+st*.166;arrow(x+.073,.75,x+.073,.62);node(x,.43,.14,.18,'Stack '+str(st),blue);node(x,.02,.14,.33,'4 Normal\n2 ATT\n2 EXP',green)
end('Each stack contains 16 channels, 32 pseudo-channels, 64 slices and 1,024 banks. The 4:2:2 split is fixed for this study.')
new(2,'Clock domains share physical time','A completion wakes a consumer at its first legal edge. No cycle counts are added across devices.')
t=j('global_clock_validation')['cross'][0]['arrival_ps']
for i,(k,name) in enumerate([(769,'HBM'),(1000,'EXP'),(2000,'ATT')]):
 x=np.arange(align(t-1200,k),t+5700,k)-t;ax.scatter(x,np.full(len(x),i),s=55,color=blue);a=align(t,k)-t;ax.scatter([a],[i],s=130,color=green);ax.text(a+90,i+.14,f'+{a} ps')
ax.set(yticks=[0,1,2],yticklabels=['HBM   769 ps','EXP   1000 ps','ATT   2000 ps'],ylim=(-.4,2.5),xlabel='Time relative to arrival (ps)');ax.axvline(0,color=rust,ls='--');end('Green markers show consumer wake-up. The red line is an observed arrival at '+str(t)+' ps.')
new(3,'GPU and PIM endpoint paths','A is diagnostic only. B through E use the shared transfer budget. F stays disabled.',.06);ax.axis('off')
node(.01,.36,.16,.28,'GPU',ink);node(.26,.33,.18,.34,'Shared port\n+ stack base',blue);arrow(.18,.5,.25,.5)
for y,k,z in [(.72,'A   read / write','Normal'),(.39,'B   input  /  C   output','ATT   /   S0'),(.06,'D   input  /  E   output','EXP   /   L32')]:
 arrow(.45,.50,.51,y+.11);node(.52,y,.24,.22,k,blue);arrow(.77,y+.11,.82,y+.11);node(.83,y,.15,.22,z,green)
end('Channel controller and command bus are shared. DQ and TSV belong to a pseudo-channel. Local supply stays inside the PU loop.')
flow(4,'One active ATT context per slice','The append barrier drains dirty VTB data before another request can take the slice.',['Reserve pages','Prompt KV','Save descriptor','Restore request','Append K / V','Drain and save','Restore for GQA','Return FP32','Save length','Release at end'],5,'K3 R0 and R2 shared slice 1. Four native restores each checked 544 physical read-after-write lines.')
flow(5,'A credit follows each cold row until its return','The window is finite. A full window blocks the next row until the current window retires.',['GPU pending','In flight','EXP endpoint','ECG wait','Gate / Up / Down','Result held','Return + ACK','Release credit'],4,'16 rows is a diagnostic assumption. The 46-row native group used 16 + 16 + 14. Device storage remains unresolved.')
for i,ph in [(6,'Prefill'),(7,'Decode')]:
 flow(i,ph+' follows strict dependency order','Read the first row left to right and follow the arrows. Each middle layer repeats 48 times.', ['Embedding\n+ positions','Norm and QKV','Q / K norm\n+ RoPE','GPU SDPA' if i==6 else 'Append KV','KV write' if i==6 else 'ATT GQA + cast','O + residual','Norm + router','Top-8 + gather','Hot experts','Cold P2 + return','Scatter','Weighted sum','Residual\nnext layer','Final norm\nLM head','Sampling'],5,'One Prefill produces output 1. Fifteen Decode steps produce outputs 2 through 16. No terminal probe.')
new(8,'GPU timing coverage after exact-key review','Counts cover 2,377,565 logical GPU calls in all 60 batches. The two rightmost classes lack durations.')
v=j('gpu_latency_coverage_final')['counts'];bars=ax.bar(['Exact lookup','Interpolation','Unsupported','Blocked'],v.values(),color=[green,blue,rust,rust],width=.6)
ax.set_ylim(0,2150000);ax.bar_label(bars,labels=[f'{x:,}' for x in v.values()],padding=5);ax.set_yticks([0,500000,1000000,1500000,2000000],['0','0.5M','1M','1.5M','2M']);end('Model B retains the original training brackets. Former holdout points in v2 are exact lookups only.')
new(9,'Six simultaneous releases in the native probe','First request per stack, each released at 0 ps. Normal-memory traffic is isolated from Mode A.')
ts=j('multi_stack_timing_validation')['timeline'][:6]
for i,x in enumerate(ts):
 ax.barh(i,x['end_ps']/1000,color=green if i in [0,2] else blue,height=.54);ax.text(x['end_ps']/1000+.35,i,str(x['end_ps']/1000)+' ns',va='center')
ax.set(yticks=list(range(6)),yticklabels=[x['device'] for x in ts],xlim=(0,45),xlabel='Native completion (ns)');ax.invert_yaxis();end('Green marks writes and blue marks reads. This is an isolated timing test.')
new(10,'Layer 6 in K1 follows the blocking order','Ordinal axis only. Each marker is a graph node. The two rows share no elapsed-time scale.')
events=data('single_layer_events')
for s in [0,1]:
 a=[x for x in events if int(x['step'])==s]
 for x in a:
  k=x['op'];col=green if k=='GateUpDown' or k=='GQA' else rust if '_to_' in k else blue
  ax.scatter(int(x['uid']),s,c=col,marker='|',s=520)
 ax.text(len(a)+2,s,str(len(a))+' nodes',va='center')
ax.set(yticks=[0,1],yticklabels=['Prefill','Decode 1'],ylim=(-.6,1.6),xlim=(-3,178),xlabel='Dependency ordinal');end('Green shows PU computation. Red shows protocol boundaries. Blue covers GPU and other control nodes. Full timing is blocked.')
new(11,'All 16 generation steps retire in each replay','Functional node counts across 48 layers per step. Columns show sequence order only.')
a=j('functional_steps');mat=np.array([x['nodes'] for x in a]).reshape(6,16);im=ax.imshow(mat,aspect='auto',cmap='GnBu',norm='log')
ax.set(xticks=range(16),xticklabels=['P']+list(range(1,16)),yticks=range(6),yticklabels=[x['batch'] for x in a[::16]],xlabel='Prefill followed by Decode steps');fig.colorbar(im,ax=ax,label='Nodes (log scale)');end('The other 54 batches have dependency and conservation checks only. No full-model timing is inferred.')
new(12,'Known GPU work in six representative batches','Operator medians and interpolations only. Missing work, PIM execution and communication are excluded.')
x=np.arange(6);prev=np.zeros(6)
for k,c in [('EXACT_LOOKUP',green),('INTERPOLATED',blue)]:
 y=np.array([float(r[k] or 0) for r in data('baseline_time_breakdown')]).reshape(6,16).sum(1)/1e6
 ax.bar(x,y,bottom=prev,color=c,width=.58,label=k);prev+=y
ax.legend(frameon=False,loc='upper left');ax.set(xticks=x,xticklabels=[r['batch'] for r in a[::16]],ylabel='GPU work (ms)');end('These are sums over known operations only. TTFT, TPOT, end-to-end latency and throughput are withheld.')
new(13,'Normal DRAM headroom after runtime reservations','Reference capacity, Prefill. PIM buffers cannot borrow this headroom.')
v=sorted((r['case'][:2],int(r['remaining_B'])/1e9) for r in data('runtime_capacity_scenarios') if r['scenario']=='reference' and 'Prefill' in r['case'] and r['kind']=='Normal' and int(r['pressure_B'])==0)
bars=ax.bar([x for x,y in v],[y for x,y in v],color=[blue]*5+[green],width=.57);ax.bar_label(bars,fmt='%.2f',padding=4);ax.set(ylim=(0,5.4),ylabel='Remaining capacity (GB)');end('K6 retains 0.562 GB under additional workspace stress. The actual library workspace and endpoint storage remain unverified.')
new(14,'Serialized transfer service depends on link assumptions','32-byte control header per fragment. Results show isolated service demand, with no queueing or PU time.')
for i,(k,c) in enumerate([('conservative',ink),('reference',blue),('optimistic',green)]):
 seq=[r for r in data('conditional_performance_scenarios') if r['scenario']==k and r['header_B']=='32']
 ax.bar(x+(i-1)*.23,[int(r['service_ps'])/1e9 for r in seq],width=.22,color=c,label=k.title())
ax.set(xticks=x,xticklabels=[r['batch'] for r in seq],ylabel='Scenario service (ms)');ax.legend(frameon=False);end('All three scenarios are uncalibrated. The same GPU port serves the six stacks.')
new(15,'Execution evidence and freeze decisions','Only the trace-driven functional path has conditional admission.',.06);ax.axis('off')
for i,k in enumerate(['Functional execution','Conditional timing execution','Functional freeze','Timing freeze','Formal performance','PIPE implementation']):
 y=.86-i*.165;ax.text(.02,y+.05,k,va='center',weight='bold',fontsize=12)
 node(.39,y,.21,.105,'CONDITIONAL_GO' if not i else 'NO_GO',green if not i else rust,10)
 ax.text(.64,y+.05,['Six untimed batches','GPU gaps and native scope','Endpoint storage','No full timed batch','Numerics and calibration','Baseline review pending'][i],va='center')
end('Research review required. No freeze flag has been set and no downstream experiment has started.')
sheet=Image.new('RGB',(1320,5*242),'white')
for n in range(1,16):
 f=dest/f'{n:02}.pdf';target=TMP/f'page{n}'
 subprocess.run(['/usr/bin/pdftoppm','-scale-to','880','-singlefile','-png',str(f),str(target)],check=True)
 img=Image.open(str(target)+'.png');img.thumbnail((440,242));sheet.paste(img,((n-1)%3*440,(n-1)//3*242))
sheet.save(Q/'figure_review.png')
