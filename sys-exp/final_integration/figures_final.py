from util_final import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import subprocess
p=R/'figures';p.mkdir(exist_ok=True)
navy,blue,teal,rust,muted,amber='#15324a','#2368ae','#008677','#b34633','#536c80','#df9635'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b9c6cd','text.color':navy,'axes.labelcolor':navy,'xtick.color':muted,'ytick.color':navy})
def data(n):return rows(R/(n+'.csv'))
def info(n):return read(R/(n+'.json'))
def start(i,title,desc,left=.10):
 global ax,fig,idx
 idx=i;fig=plt.figure(figsize=(12,6.6));fig.text(.054,.902,title,fontsize=20,weight='bold')
 fig.text(.054,.833,desc,color=muted,fontsize=11.6);fig.text(.948,.91,f'FINAL    /    {i:02}',ha='right',weight='bold',color=teal)
 ax=fig.add_axes([left,.18,.945-left,.55]);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
def end(note):
 fig.text(.054,.045,note,color=muted,fontsize=10)
 for ext in ['png','svg','pdf']:fig.savefig(p/f'fig_{idx:02}.{ext}',dpi=150)
 plt.close(fig)
def legend(n=3):ax.legend(frameon=False,ncol=n,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0,fontsize=10)
def box(x,y,w,h,t,c):
 ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.004,rounding_size=.012',fc=c,ec='none'))
 ax.text(x,y,t,color='white',fontsize=11,weight='bold',ha='center',va='center')
def arrow(x,y,u,v):ax.annotate('',(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=muted,lw=1.8))
def paired(a,b,labels,unit,colors=(blue,teal)):
 x=np.arange(len(a));ax.bar(x-.21,a,.42,color=colors[0],label=labels[0]);ax.bar(x+.21,b,.42,color=colors[1],label=labels[1]);ax.set_ylabel(unit);legend()
def cases():ax.set_xticks(range(6),[f'K{j}' for j in range(1,7)])
start(1,'From A100 evidence to logical work','Independent branches keep deployment decisions isolated from evaluation.',.055)
ax.axis('off');m=info('gpu_data_integrity_report')
box(.129,.5,.25,.31,f"SHA-256 verified\n{m['parquet_files']} canonical files\n{m['unique_canonical_bytes']/1e9:.3f} GB",navy)
for y,n,t in zip([.83,.5,.17],['PROFILE','Calibration','EVALUATION'],[f"{info('profile_count_validation')['total']:,} selections   →   E3",f"{m['gpu']['lookup']:,} non-local training rows",f"{info('full_model_dependency_validation')['graphs']} graphs   →   audit"]):
 box(.463,y,.23,.21,n,blue);box(.81,y,.36,.21,t,teal);arrow(.26,.5,.34,y);arrow(.583,y,.622,y)
end('Source   /   gpu_data_integrity_report.json and validated import manifests. No device timing is composed.')
d=data('old_new_classification_comparison')
def roll(k):return np.array([sum(k(r) for r in d if int(r['layer_id'])==l) for l in range(48)])
start(2,'Coverage of layer-local expert identities','Nonzero Decode observations per layer, out of 128 experts.')
paired(roll(lambda r:int(r['old_count'])>0),roll(lambda r:int(r['new_count'])>0),['Pilot','PROFILE'],'Experts');ax.set_xlabel('Layer');end('Source   /   old_new_classification_comparison.csv   •   Observation horizons differ.')
start(3,'Cold set turnover','Fixed 32 cold identities per layer. A replacement removes one identity and admits another.')
changed=roll(lambda r:r['changed']=='1' and r['current']=='COLD')
ax.bar(range(48),32-changed,label='Retained',color=blue);ax.bar(range(48),changed,bottom=32-changed,label='New cold',color=amber);legend();ax.set_xlabel('Layer');ax.set_ylabel('Identities');end('Source   /   old_new_classification_comparison.csv   •   No evaluation feedback.')
ec=data('ecg_profile_load')
start(4,'E3 slot occupancy','One ECG owns four banks. Each slice has four ECGs and 16 resident experts.')
q=Counter(int(x['slots']) for x in ec);bars=ax.bar(range(1,7),[q[j] for j in range(1,7)],color=[blue]*5+[rust]);ax.bar_label(bars,padding=4);ax.set_ylim(0,max(q.values())*1.15);ax.set_xlabel('Resident experts per ECG');ax.set_ylabel('ECGs');end('Source   /   ecg_profile_load.csv   •   Six is the capacity limit.')
def heat(a,label):
 ax.grid(False);im=ax.imshow(np.array(a).reshape(48,8).T,aspect='auto',cmap='viridis',interpolation='nearest');ax.set_xlabel('Layer');ax.set_ylabel('ECG within layer');fig.colorbar(im,ax=ax,pad=.02,label=label)
start(5,'Frequency input by physical ECG','Both slices of each layer, in group and ECG order.');heat([int(x['profile_choices']) for x in ec],'PROFILE selections');end('Source   /   ecg_profile_load.csv   •   Pair counts are passed to E3 with its original zero coefficient.')
d0=data('ecg_evaluation_load')
start(6,'Independent evaluation load by ECG','Sum of routed expert rows over Prefill and Decode. No timing weights applied.')
heat([sum(int(x['rows']) for x in d0 if x['ecg']==r['ecg_uid']) for r in ec],'Expert rows');end('Source   /   ecg_evaluation_load.csv   •   See table for separate phase counts.')
s=[r for r in data('stack_capacity_validation') if r['case']=='K6_Prefill' and r['scenario']=='reference']
start(7,'Six-stack allocation at K6 Prefill','Reference scenario, including the original fixed pools and temporary scratch.')
base=np.zeros(6)
for k,n,c in zip(['static_B','scratch_B','remaining_B'],['Static + KV reserve','Scratch','Unallocated'],[blue,teal,'#cbd9e2']):
 v=np.array([int(r[k])/2**30 for r in s]);ax.bar(range(6),v,bottom=base,color=c,label=n);base+=v
ax.set_xticks(range(6),[x['uid'] for x in s]);ax.set_ylabel('GiB');legend();end('Source   /   stack_capacity_validation.csv   •   Unallocated capacity is domain-specific.')
cov=data('gpu_latency_coverage_by_workload')
start(8,'Lookup coverage depends on the denominator','Steady BF16 kernel inventory. Last bar excludes all unknown durations.',.19)
base=np.zeros(5)
for r,c in zip(cov[:4],[blue,teal,amber,rust]):
 v=np.array([float(r[k] or 0)*100 for k in ['shape_share','calls_share','token_visits_share','FLOPs_share','known_ns_share']]);ax.barh(range(5),v,left=base,label=r['status'].replace('_',' ').title(),color=c);base+=v
ax.set_yticks(range(5),['Shapes','Calls','Token visits','Matrix FLOPs','Known time']);ax.set_xlim(0,100);ax.set_xlabel('Share (%)');legend(4);end('Source   /   gpu_latency_coverage_by_workload.csv   •   Matrix FLOPs exclude indexing, casts and elementwise work.')
start(9,'Interpolation and gaps by workload','Distinct required shapes per case, merging identical keys across batches.')
base=np.zeros(6)
for status,c in [('INTERPOLATED',teal),('BLOCKED',rust),('UNSUPPORTED',amber)]:
 v=np.array([int(x['shapes']) for x in cov if x['phase']=='ALL' and x['case']!='ALL' and x['status']==status]);ax.bar(range(6),v,bottom=base,label=status.title(),color=c);base+=v
legend();cases();ax.set_ylabel('Shapes');end('Source   /   gpu_latency_coverage_by_workload.csv   •   Missing durations remain unset.')
start(10,'Cold activation fraction','Cold selections divided by all Top-8 selections in a phase.')
paired(*[[100*float(r['cold_activation']) for r in data('cold_activation_statistics_verified') if r['case']!='ALL' and r['phase']==ph] for ph in ['PREFILL','DECODE']],['Prefill','Decode'],'Selections (%)');cases();end('Source   /   cold_activation_statistics_verified.csv   •   Identity fraction is fixed at 25%.')
start(11,'Distribution of routed cold rows across stacks','Each phase is normalized by its own cold row count.')
v=[]
for ph in ['PREFILL','DECODE']:
 x=np.array([int(r['rows']) for r in data('stack_task_distribution') if r['case']=='ALL' and r['kind']=='cold' and r['phase']==ph]);v.append(100*x/x.sum())
paired(*v,['Prefill','Decode'],'Cold rows (%)');ax.set_xticks(range(6),[f'S{i}' for i in range(6)]);end('Source   /   stack_task_distribution.csv   •   Logical workload only.')
start(12,'Normal DRAM headroom at K6 Prefill','Independent stress increments on top of the analytical budget.',.22)
s=[r for r in data('workspace_capacity_sensitivity') if r['case']=='K6_Prefill' and r['scenario'] not in ('limit','one_page_over')]
v=[int(r['margin_B'])/2**30 for r in s];a=ax.barh(['Declared','Peak reserve gap','Residual + gap','Full logits'],v,color=[teal]*3+[rust]);ax.bar_label(a,fmt='%.2f',padding=5);ax.axvline(0,c=navy);ax.set_xlim(-.75,2.1);ax.set_xlabel('Remaining GiB');end('Source   /   workspace_capacity_sensitivity.csv   •   Stress increments can overlap known buffers.')
start(13,'Strict blocking within one layer','Ordered stages derived from K1-00, layer 0. Repeated expert calls are grouped for display.',.05)
ax.axis('off')
for y,ph in zip([.73,.26],['prefill','decode']):
 nodes=info(ph+'_task_graph_sample')['nodes'];ops=Counter(x['op'] for x in nodes)
 labels=['Norm + QKV\nQK norm, RoPE','SDPA + KV write' if ops['SDPA'] else 'Append + GQA','O + residual\nNorm + router',f"Gather + hot\n{ops['HotExpert']} calls",f"Cold + return\n{ops['GateUpDown']} calls",'Scatter + sum\nResidual']
 ax.text(.005,y+.17,ph.upper(),weight='bold',color=muted)
 for j,t in enumerate(labels):
  x=(j+.5)/6;box(x,y,.143,.24,t,[blue,teal,blue,blue,rust,blue][j])
  if j:arrow(x-.092,y,x-.076,y)
end('Source   /   *_task_graph_sample.json   •   Casts, link dependencies and each dispatch order are explicit in the JSON.')
start(14,'Readiness boundaries','Input integration permits limited development. Physical timing and freeze gates remain closed.',.055)
ax.axis('off')
for i,(name,k) in enumerate(zip(['00C implementation','00C timing','Formal performance','Platform freeze'],['00C_IMPLEMENTATION_READINESS','00C_TIMING_EXECUTION_READINESS','FORMAL_END_TO_END_PERFORMANCE_READINESS','HETERO_PIM_BASE_FREEZE_READINESS'])):
 y=.88-.25*i;st=info('integration_readiness_final')[k];box(.32,y,.55,.175,name,navy);box(.79,y,.33,.175,st,amber if st.startswith('CONDITIONAL') else rust)
end('Source   /   integration_readiness_final.json   •   No subsequent experiment started.')
overview=Image.new('RGB',(1200,7*340),'#edf1f4')
for i in range(14):
 file=p/f'fig_{i+1:02}';subprocess.run(['/usr/bin/pdftoppm','-singlefile','-scale-to','596','-png',str(file)+'.pdf',str(W/'page')],check=True)
 overview.paste(Image.open(W/'page.png'),(600*(i%2),340*(i//2)))
overview.save(p/'overview.png')
