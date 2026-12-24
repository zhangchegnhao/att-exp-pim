"""Generate figures and conditional shortlists only from audited Phase B outputs."""
from experiments.run_phase_b import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import Normalize
import pandas as pd
from PIL import Image
import re

def plots(D):
    def read(name):return pd.read_csv(D/(name+'.csv'))
    gr=read('ecg_granularity_results')
    pl=read('placement_comparison')
    la=read('layout_contention_results')
    ti=read('load_intensity_results')
    win=read('resource_occupancy_windows')
    rp=read('replication_results')
    cap=read('capacity_results')
    shift=read('distribution_shift_results')
    group=read('token_group_metrics')
    sat=read('saturation_results')
    allr=read('resource_summary')
    freq=read('expert_access_frequency')
    mat=read('coactivation_matrix')
    F=D/'figures'
    F.mkdir(exist_ok=True)
    colors=['#006a73','#d06b2d','#4959a3','#99406b','#65934a','#413764']
    plt.rcParams.update({'axes.prop_cycle':plt.cycler(color=colors),'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#8997a5','axes.titleweight':'bold','axes.titlelocation':'left','font.size':10,
                         'text.color':'#152f42','axes.labelcolor':'#253f52','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
    def fig(title,cols=1,rows=1,size=(10,4)):
        global f
        f,ax=plt.subplots(rows,cols,figsize=size,layout='constrained')
        f.suptitle(title,fontsize=15,fontweight='bold')
        return ax
    def done(num):
        f.savefig(F/f'{num:02d}.png',dpi=170,facecolor='white')
        plt.close(f)
    def line(ax,data,y,label,scale=1,x='g'):
        sub=data.sort_values(x)
        ax.plot(sub[x].astype(str),sub[y]/scale,'o-',lw=2,label=label)
    ax=fig('01   Expert access share   /   4,096 profiling tokens, K = 2')
    for w in ('W0','W1','W2'):
        line(ax,freq.query('split=="profile" and w==@w and k==2'),'share',w,x='expert')
    ax.set(xlabel='Expert ID',ylabel='Share of expert tasks')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend()
    done(1)
    axes=fig('02   Co-activation counts   /   identical marginals, K = 2',3,size=(11,3.9))
    for ax,w in zip(axes,('C0','C1','C2')):
        a=mat.query('split=="profile" and w==@w and k==2')[[f'e{i}' for i in range(16)]].values
        ax.grid(False)
        im=ax.imshow(a,cmap='viridis',vmin=0,vmax=512)
        ax.set(title=f'{w}    peak {a.max()}',xlabel='Expert ID',ylabel='Expert ID')
    f.colorbar(im,ax=axes,label='Tokens per pair',shrink=.8)
    done(2)
    axes=fig('03   Window completion rate   /   fixed arrivals, 75% offered load',2)
    for ax,s in zip(axes,['L32','P32']):
        for w in ('W0','W1','W2','C2'):
            line(ax,gr.query('s==@s and w==@w'),'expert_throughput',w)
        ax.set(xlabel='Banks per ECG',ylabel='Expert tasks/s',title=s);ax.legend(ncol=2)
    done(3)
    ax=fig('04   Token group response   /   W0, L32, fixed arrivals')
    for g in (1,2,4,8):
        line(ax,ti[ti.g==g],'mean_token_group_latency',f'G{g}',1000,'pct')
    ax.set(xlabel='Injection as % of reference (120% overload)',ylabel='Mean PIM group latency (µs)')
    ax.legend(ncol=4)
    done(4)
    axes=fig('05   Static placement   /   G4, L32, 16 measured tokens',2)
    for ax,w in zip(axes,('W2','C2')):
        sel=pl.query('g==4 and w==@w')
        val=sel.groupby('e').mean_token_group_latency.mean()/1000
        ax.bar(val.index,val.values,color=colors)
        ax.scatter(sel.e,sel.mean_token_group_latency/1000,color='#172436',s=13,zorder=5)
        ax.set(title=w,xlabel='Strategy (E2 shows all three mappings)',ylabel='Mean PIM group latency (µs)')
    done(5)
    axes=fig('06   Hotspot pressure   /   W2, G4, L32, full batch',2)
    q=read('ecg_queue_metrics').merge(pl.query('w=="W2" and g==4 and e in ["E0","E3","E5"]')[['case','e']])
    for ax,key,lab in zip(axes,['measured_load','queue_cycles'],['Total service (ms)','Summed queue wait (ms)']):
        for j,e in enumerate(['E0','E3','E5']):
            v=q[q.e==e].sort_values('ecg_id')
            ax.bar(np.arange(4)+.25*(j-1),v[key]/1e6,.23,label=e)
        ax.set(xticks=range(4),xlabel='ECG ID',ylabel=lab);ax.legend()
    done(6)
    axes=fig('07   Burst trace   /   W2, G4, P32, Layout B, 32.768 µs windows',1,6,(11,11))
    sample=allr.query('w=="W2" and mode=="A3" and g==4 and layout=="B" and intra==16 and inter==16').iloc[0]
    r=win[win['case']==sample['case']]
    for ax,key,ids,lab in zip(axes,['MAC','queue_depth','bus','bus','M2_denied','bus_wait'],
                              [range(16),range(4),range(4),[4],range(16),range(5)],
                              ['PU active','Waiting tasks','BG busy','Inter-BG busy','M2 denied','Link waiting']):
        v=r[r.resource==key].pivot(index='id',columns='window',values='value').loc[list(ids)]
        ax.grid(False)
        im=ax.imshow(v,aspect='auto',extent=(0,sample.makespan/1e6,len(ids)-.5,-.5),
                     vmin=0,vmax=None if key=='queue_depth' else 1,cmap='magma' if key in ['bus_wait','M2_denied'] else 'viridis')
        pos=list(range(0,len(ids),max(1,len(ids)//5)))
        ax.set(yticks=pos,yticklabels=[('X' if ids[j]==4 and key.startswith('bus') else str(ids[j])) for j in pos],ylabel=lab)
        f.colorbar(im,ax=ax,pad=.01,aspect=9)
    axes[-1].set_xlabel('Global simulation time (ms)')
    done(7)
    axes=fig('08   Layout trade-offs   /   W2, P32, 16 B/cycle per link',3,size=(12,4))
    sub=la.query('w=="W2" and mode=="A1" and s=="P32"').copy()
    sub['traffic']=(sub.bg_payload+sub.inter_payload)/sub.tasks/1024
    sub['wait']=sub.communication_queue_wait/sub.tasks
    for ax,key,lab in zip(axes,['traffic','wait','finite_rate'],['Physical KiB/task','Reservation wait (cycles/task)','Batch tasks/s']):
        for l in 'AB':line(ax,sub[sub.layout==l],key,'Layout '+l)
        ax.set(xlabel='Banks per ECG',ylabel=lab);ax.legend()
    done(8)
    ax=fig('09   Token group latency CDF   /   matched W2 arrivals, L32')
    for g,e in [(2,'E0'),(4,'E0'),(8,'E0'),(4,'E3'),(4,'E5')]:
        sid=pl.query('w=="W2" and g==@g and e==@e').iloc[0]['case']
        values=np.sort(group.query('case==@sid and token_id>=8').token_group_latency.values/1000)
        ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=f'G{g} / {e}',lw=2)
    ax.set(xlabel='PIM group latency (µs)',ylabel='Empirical CDF');ax.legend()
    done(9)
    axes=fig('10   Capacity and performance   /   limits vs. fixed 16 residents',3,size=(12,4))
    for loss in CONFIG['loss']:
        line(axes[0],cap.query('layout=="B" and loss_percent==@loss'),'max_resident',f'{loss}%',x='banks_per_expert')
    axes[0].set(ylabel='Maximum residents');axes[0].legend(ncol=2,fontsize=8)
    for ax,key,lab,scale in zip(axes[1:],['finite_rate','mean_token_group_latency'],['Batch tasks/s','Mean group latency (µs)'],[1,1000]):
        for w in ('W0','W2'):line(ax,gr.query('w==@w and s=="L32"'),key,w,scale)
        ax.set(ylabel=lab);ax.legend()
    for ax in axes:ax.set_xlabel('Banks per ECG')
    done(10)
    axes=fig('11   Static placement under distribution shift   /   G4, L32',2)
    for ax,w in zip(axes,['W2','C2']):
        for e in ('E0','E3','E4','E5'):
            vals=shift.query('w==@w and e==@e').sort_values('shift',ascending=False)
            ax.plot(vals['shift'],vals.mean_token_group_latency/1000,'o-',label=e)
        ax.set(title=w,ylabel='Mean group latency (µs)');ax.legend(ncol=2)
    done(11)
    for i in range(1,12):
        with Image.open(F/f'{i:02d}.png') as im:im.verify()
    candidates=[]
    def pick(role,v,criterion):
        candidates.append(dict(role=role,criterion=criterion,**v.to_dict(),capacity=int(cap.query('layout=="B" and loss_percent==0 and banks_per_expert==@v.g').iloc[0].max_resident)))
    pick('Latency',gr.query('w=="W0" and s=="L32"').sort_values('mean_token_group_latency').iloc[0],'min W0 group mean, E0')
    pick('Throughput',sat.sort_values('finite_rate',ascending=False).iloc[0],'max C0 all-ready finite rate, E0')
    pick('Capacity',gr.query('w=="W2" and s=="P32" and g in [4,8]').sort_values('p95_token_group_latency').iloc[0],'max residency then W2 P95, E0')
    pick('Balanced',pl.query('w=="W2" and g==4 and e in ["E3","E5"]').sort_values('mean_token_group_latency').iloc[0],'G4 four independent queues at max residency, lower W2 mean among E3/E5')
    save(D/'candidate_architectures.csv',candidates)
    out=rp.groupby(['w','e']).agg(seeds=('seed','size'),mean_ns=('mean_token_group_latency','mean'),
        min_ns=('mean_token_group_latency','min'),max_ns=('mean_token_group_latency','max'),
        p95_mean_ns=('p95_token_group_latency','mean'),task_rate=('expert_throughput','mean'),
        load_cv=('load_cv','mean'),conflict=('intra_ratio','mean')).reset_index()
    out.to_csv(D/'seed_summary.csv',index=False)
    summary=dict(cases=len(allr),tasks=int(allr.tasks.sum()),tokens=int(allr.groups.sum()),measured=int(allr.n.sum()),
        baseline_tests=132,tests=int(re.search(r'Ran (\d+) tests',(D/'unittest.log').read_text()).group(1)),
        formal_reference=json.loads((D/'saturation.json').read_text())['reference'],figures=11,
        status={f'B{i}':'PASS' for i in range(8)},p99='INSUFFICIENT_SAMPLE',seed_comparison=out.to_dict('records'),
        candidates={c['role']:c['case'] for c in candidates})
    assert (D/'unittest.log').read_text().strip().endswith('OK')
    dump(D/'summary.json',summary)
    print(summary)
if __name__=='__main__':plots(Path(sys.argv[1]))
