from analysis00 import *
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c7d1d8','axes.labelcolor':'#304557','text.color':'#152f40','ytick.color':'#364e60','xtick.color':'#364e60','axes.axisbelow':True,'legend.frameon':False})
folder=Q/'figures';folder.mkdir(exist_ok=True)
blue,teal,red,gray,gold,pale='#285478','#00877e','#cc5835','#8193a3','#edb647','#dae5e9'
def page(title,n=1,h=4.4):
 global f
 f,axs=plt.subplots(1,n,figsize=(11,h),squeeze=False)
 f.subplots_adjust(left=.095,right=.97,top=.78,bottom=.20,wspace=.28)
 f.text(.06,.88,title,fontsize=16,weight='bold')
 for ax in axs[0]:ax.grid(axis='y',color='#e7edef');ax.tick_params(length=0,pad=6)
 return axs[0] if n!=1 else axs[0,0]
def export(i,note):
 f.text(.06,.045,note,fontsize=9,color='#486172')
 f.savefig(folder/f'{i:02}.png',dpi=165);plt.close(f)
def v(a,k):return np.array([float(x[k]) for x in a])
X=np.arange(6);labels=['K'+str(i+1) for i in X]
def batches(ax):ax.set_xticks(X,labels)
def select(name,b='B1'):return [r for r in data(name) if r['baseline']==b]
tg=data('pu_joint')
ax=page('Two EXP slices   /   native execution of the same 16 rows')
for i,k in enumerate(['B0','B1']):
 for x in tg:
  if x['sequence']!='K3-02-A-'+k:continue
  t,q,u,z=[int(x[r])/1e9 for r in ['grant','start','end','release']]
  lane=int(x['lane']);y=3-i*2-lane
  ax.barh(y,z-t,left=t,height=.64,color=pale);ax.barh(y,u-q,left=q,height=.56,color=[teal,blue][lane],edgecolor='white',linewidth=.5)
ax.set_yticks(range(4),['B1   S0.7','B1   S0.3','B0   S0.7','B0   S0.3']);ax.set_xlabel('Time from synchronized release (ms)')
export(1,'K3-02 native probe  /  Core intervals in color, credit envelopes in gray. Includes delayed consumers. No GPU kernel time.')
ax=page('Two slices can run together, but cold rows often run alone')
for i,(phase,op,name,col) in enumerate([('Prefill','PAGE','KV store',gray),('Decode','ATT','Decode ATT',teal),('Prefill','EXP','Prefill EXP',red),('Decode','EXP','Decode EXP',gold)]):
 r=[x for x in select('stage_imbalance_statistics') if x['phase']==phase and x['device']==op]
 ax.bar(X+(i-1.5)*.18,v(r,'avg_simultaneous_when_active'),.165,label=name,color=col)
batches(ax);ax.set_ylim(0,2.6);ax.set_ylabel('Active slices during core service');ax.legend(ncol=4,loc='upper center')
export(2,'B1 exploratory  /  Sum of per-slice core time divided by the union of core intervals. Each class has 96 physical slices.')
a,b=page('Timing accuracy and completion order are different tests',2)
r=[x for x in data('concurrent_model_validation') if x['split']=='blind']
for i,k in enumerate(['EXP','PAGE','ATT']):
 y=v([x for x in r if x['op']==k],'core_pct')
 a.bar(i-.16,y.mean(),.3,color=blue,label='Mean' if i==0 else None);a.bar(i+.16,np.percentile(y,95),.3,color=teal,label='P95' if not i else None)
a.set_xticks(range(3),['EXP','KV store','ATT']);a.set_ylabel('Absolute timing error (%)');a.legend()
r=[x for x in data('core_order') if x['op']=='EXP' and x['split']=='blind']
xx=v(r,'native_delta_ps')/1e6;yy=v(r,'model_delta_ps')/1e6
b.axhline(0,color=gray);b.axvline(0,color=gray)
for x,y in set(zip(xx,yy)):
 count=sum((xx==x)&(yy==y));b.scatter(x,y,s=count*24,color=red if x*y<=0 else teal)
b.set_xlabel('Native finish difference (µs)');b.set_ylabel('L3 finish difference (µs)');b.set_xlim(-4.5,6.5)
export(3,'Blind comparisons  /  Repeated coordinates grouped. Ties and inversions prevent first-ready use. Only the barrier is visible to B1.')
a,b=page('What occupies one cold row and the full Prefill stage?',2)
r=data('native_cycle_decomposition');left=np.zeros(8)
for k,c,n in [('any_MAC_ns',teal,'MAC active'),('no_MAC_wait_weight_ns',red,'Waiting only'),('other_ns',gray,'Other')]:
 values=v(r,k)/1e3;a.barh(np.arange(8),values,left=left,color=c,label=n);left+=values
a.set_xlabel('Native row time (µs)');a.set_ylabel('Probe row');a.set_xlim(0,405)
a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,fontsize=8)
r=[x for x in select('cold_expert_service_breakdown') if x['phase']=='Prefill']
b.bar(X,v(r,'service_sum_ms')/1000,color=pale,label='Sum of cores');b.bar(X,v(r,'critical_ms')/1000,color=blue,label='Joined time');batches(b);b.set_ylabel('B1 Prefill EXP (s)');b.legend()
export(4,'Left  /  Any MAC wins when other banks wait. Right  /  Exploratory replay of actual routed rows, with unchanged per-row weight traffic.')
axes=page('The critical path changes after the first token',2)
for a,phase in zip(axes,['Prefill','Decode']):
 r=select(phase.lower()+'_critical_path');bot=np.zeros(6)
 for ks,n,c in [(['EXP'],'Cold',red),(['ATT','PAGE'],'ATT / KV',teal),(['gpu_hot'],'Hot',blue),(['gpu_base','gpu_combine','gpu_cast_cold','gpu_prefill_attention'],'Other GPU',gray),(['wire','pei','alignment'],'I/O',gold)]:
  y=sum(v(r,k+'_ms') for k in ks)/v(r,'total_ms')*100;a.bar(X,y,bottom=bot,color=c,label=n);bot+=y
 batches(a);a.set_xlabel(phase);a.set_ylim(0,102);a.set_ylabel('Share of phase (%)')
axes[1].legend(ncol=5,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1))
export(5,'B1 exploratory  /  Decode includes all 15 steps. KV stores are charged to ATT. Input text, routing and task mix differ by batch.')
a=page('Baseline time by resource and batch')
r=data('b0_b1_comparison');bot=np.zeros(12);idx=np.repeat(X,2)+np.tile([-.19,.19],6)
for ks,n,c in [(['EXP'],'EXP',red),(['ATT'],'ATT / KV',teal),(['GPU'],'GPU',blue),(['wire','pei','alignment'],'I/O',gold)]:
 y=sum(v(r,k+'_ms') for k in ks)/1000;a.bar(idx,y,bottom=bot,color=c,label=n,width=.35);bot+=y
a.legend(ncol=4,loc='upper left');a.set_ylabel('End-to-end time (s)');batches(a)
export(6,'Exploratory model  /  Each pair shows B0 on the left and B1 on the right. All GPU calls and explicit communication volumes match.')
a=page('K6 first Decode step   /   layer 0 busy and idle intervals')
with gzip.open(Q/'layer_timelines.csv.gz','rt') as fp:r=[x for x in csv.DictReader(fp) if x['batch']=='K6-00' and x['base']=='B1' and x['step']=='1']
o=int(r[0]['origin']);end=int(r[-1]['finish'])
for k in range(3):a.barh(k,(end-o)/1e9,color=pale,height=.56)
for x in r:
 k={'ATT':1,'EXP':0}.get(x['op'],2);a.barh(k,(int(x['end'])-int(x['start']))/1e9,left=(int(x['start'])-o)/1e9,color=[red,teal,blue][k],height=.56)
a.set_yticks(range(3),['EXP','ATT','GPU']);a.set_xlabel('Time from layer entry (ms)')
export(7,'B1 exploratory  /  Gray means no core is executing in that class. Transfers, waits and barriers remain part of elapsed time.')
a,b=page('Cold routing concentrates work within each layer',2)
r=[x for x in data('weight_traffic_analysis') if x['phase']=='Prefill'];a.bar(X,v(r,'rows')/1000,color=pale,label='All rows');a.bar(X,v(r,'row_wave_floor')/1000,color=red,label='Sum of layer maxima');batches(a);a.set_ylabel('Prefill rows (thousands)');a.legend()
r=sorted([x for x in select('slice_usage') if x['phase']=='Prefill' and x['op']=='EXP' and x['batch']=='K6-00'],key=lambda x:(int(x['st']),int(x['sl'])))
im=b.imshow(v(r,'rows').reshape(6,16),aspect='auto',cmap='YlOrRd');b.grid(False);b.set_xlabel('Physical channel');b.set_ylabel('K6 stack');f.colorbar(im,ax=b,label='Rows')
export(8,'Original E3  /  Only two EXP slices serve each Prefill layer. The busiest slice bounds the number of row rounds from below.')
a,b=page('Finite queues stall even when the baseline never queues',2)
for i,g in enumerate('GH'):
 r=[x for x in data('bus_fast') if x['group']==g and x['case']=='conflict']
 a.plot(v(r,'uid'),v(r,'queue_ps')/1000,'o-',color=[blue,teal][i],label=['GPU shared','Controller'][i])
a.set_ylabel('Queue time (ns)');a.legend();a.set_xlabel('Fragment ID, including retry')
for i,g in enumerate('BE'):
 r=[x for x in tg if x['group']==g and x['arrived']!='' and x['case']!='prompt' and int(x['grant'])>int(x['arrived'])]
 b.bar(np.arange(3)+i*.32,(v(r,'grant')-v(r,'arrived'))/1e6,.3,label=['EXP','ATT'][i],color=[red,teal][i])
b.set_xticks(np.arange(3)+.16,['Normal','Conflict','Late']);b.set_ylabel('Second task pre-grant delay (µs)');b.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1))
export(9,'Left  /  B3 fragment stress under assumed service. Right  /  Native same-slice credit exclusion. These waits are outside full-batch timing.')
a,b=page('Distinct requests give a limited same-layer overlap ceiling',2)
r=data('potential_overlap_upper_bound')
for i,p in enumerate(['Prefill','Decode']):
 a.bar(X+i*.32,v([x for x in r if x['phase']==p],'phase_fraction_pct'),.30,color=[teal,red][i],label=p)
a.set_xticks(X+.16,labels);a.set_ylabel('Analytical ceiling (% of phase)');a.legend()
r=[x for x in data('overlap_windows') if x['batch']=='K6-00' and x['phase']=='Decode']
im=b.imshow(v(r,'conditional_ceiling_ps').reshape(15,48)/1e6,aspect='auto',cmap='Blues',extent=(-.5,47.5,15.5,.5));b.grid(False);b.set_xlabel('K6 layer');b.set_ylabel('Decode step');f.colorbar(im,ax=b,label='Ceiling (µs)')
export(10,'Analytical only  /  Min of B1 core intervals where distinct requests exist. No co-ready ATT–EXP pair in the executed graph.')
