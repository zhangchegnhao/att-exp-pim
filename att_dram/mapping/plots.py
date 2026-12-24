"""All figures read persisted measurements. SVG and PNG share the plotted data."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from att_dram.memory.plots import COLORS,INK


def draw(s,d):
    plt.rcParams.update({'axes.prop_cycle':plt.cycler(color=COLORS),'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#8997a5','axes.titleweight':'bold',
        'axes.titlelocation':'left','font.size':10,'text.color':INK,'axes.labelcolor':'#253f52',
        'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.hashsalt':'att05'})
    def read(key,src='raw'):
        return pd.read_csv(d/src/(key+'.csv'),low_memory=False)
    def panels(title,n=2,rows=1,size=None):
        fig,ax=plt.subplots(rows,n,squeeze=False,figsize=size or (11,4.5*rows),layout='constrained')
        fig.suptitle(title,fontsize=15,fontweight='bold',color=INK)
        return ax.flatten()
    def save(name,df):
        file=d/'figures'/('fig'+name)
        df.to_csv(file.with_suffix('.csv'),index=False)
        for ext in ['png','svg']:
            plt.gcf().savefig(file.with_suffix('.'+ext),dpi=160,
                              metadata={'Date':None} if ext=='svg' else {})
        plt.close()
    def lines(ax,df,x,y,hue,title,unit,lab=None):
        for k,z in df.groupby(hue):
            z=z.sort_values(x)
            ax.plot(z[x],z[y],marker='o',lw=1.8,ms=4,label=k)
        ax.set(xlabel=lab or x.replace('_',' ').title(),ylabel=unit,title=title)
        ax.set_xticks(sorted(df[x].unique()))
        ax.legend(frameon=False,ncol=2,fontsize=8.5)
    def bars(ax,z,keys,names,title,unit,x='design',stack=False):
        pos=np.arange(len(z))
        w=.76/(1 if stack else len(keys))
        base=np.zeros(len(z))
        for i,(k,label) in enumerate(zip(keys,names)):
            ax.bar(pos+(0 if stack else (i-(len(keys)-1)/2)*w),z[k],w,bottom=base,label=label)
            if stack:
                base=base+z[k].to_numpy()
        ax.set_xticks(pos,z[x])
        ax.set(title=title,ylabel=unit)
        ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.07))
    def close(i,name,df):
        save(f'{i:02}_{name}',df)
    def heat(a,z,r,c,y,title,fmt='.0f',limit=None):
        q=z.pivot(index=r,columns=c,values=y)
        if limit:q=q.reindex(columns=range(limit),fill_value=0).fillna(0)
        a.grid(False)
        a.imshow(q,aspect='auto',cmap='GnBu',vmin=0 if limit else None)
        a.set_xticks(range(len(q.columns)),q.columns)
        a.set_yticks(range(len(q)),q.index)
        a.set(title=title,xlabel=c.replace('_',' '),ylabel=r.replace('_',' '))
        bound=q.min().min()*.4+q.max().max()*.6
        for (i,j),value in np.ndenumerate(q.to_numpy()):
            if np.isfinite(value) and (value or not limit):
                a.text(j,i,format(value,fmt),ha='center',va='center',fontsize=9,
                       color='white' if value>bound and q.max().max()>q.min().min() else INK)
    def pair(i,key,title,z,x,hue,fields):
        ax=panels(f'{i:02}    '+title,len(fields),size=(5.3*len(fields),4.3))
        for a,(y,lab,unit) in zip(ax,fields):lines(a,z,x,y,hue,lab,unit)
        close(i,key,z)
    def compare(i,key,title,z,col,fmt='.0f',row='method',x='G'):
        ax=panels(f'{i:02}    '+title,size=(11,5.2))
        for a,(L,q) in zip(ax,z.groupby('length')):
            heat(a,q,row,x,col,f'L = {L} tokens',fmt)
        close(i,key,z)
    z=read('scaling_efficiency').query('link==16')
    pair(1,'bank_scaling','Bank scaling at 16 B/cycle per return path',z,'n','supply',
        [('cycles','Final completion','Cycles'),('consumed_bw','Delivered KV','B/cycle'),('increment','Incremental reduction','Cycles')])
    m=read('ssr_mapping_performance')
    q=m.query('length==128 and method=="Proposed"').sort_values('G').copy()
    q['KV']=q.logical_kv/1024
    q['scanned']=q.logical_reads/1024
    q['MAC']=q.macs/1e6
    a,b=panels('02    Fixed work across 32 query heads  /  L = 128')
    bars(a,q,['KV','scanned'],['Resident payload','Temporal scans'],'KV storage and logical reads','KiB','G')
    a.set_xlabel('Sharing ratio G',labelpad=22)
    b.bar(q.label,q.MAC)
    b.tick_params(axis='x',rotation=25)
    b.set(title='Useful QK + PV operations',ylabel='Million MACs')
    close(2,'workload',q)
    fixed=read('fixed_mapping')
    ids=fixed.query('length==512 and hkv==8 and method!="M0"')[['id','method']]
    z=read('kv_placement').merge(ids,on='id').groupby(['method','kv','bank']).size().rename('pages').reset_index()
    ax=panels('03    Physical mapping of 32-token pages  /  GQA-4, L = 512',2,2,(12,7))
    for a,(k,label) in zip(ax,[('M1','Head parallel'),('M2','Token parallel'),('G','Group-local'),('HT','Hybrid')]):
        heat(a,z[z.method==k],'kv','bank','pages',label+'  ·  pages per bank',limit=16)
    close(3,'mapping',z)
    compare(4,'fixed','Fixed deployments  /  final cycles, lower is better',fixed,'cycles')
    ax=panels('05    Complete layer  /  measured time and relative speed',2,2,(12,9))
    for j,(L,y) in enumerate(m.groupby('length')):
        heat(ax[j],y,'method','G','cycles',f'L = {L}  ·  final cycles')
        heat(ax[2+j],y,'method','G','speedup_m6',f'L = {L}  ·  speedup over M6','.3f')
    close(5,'ssr',m)
    z=read('sharing_policy')
    a,b=panels('06    S²R bank selection  /  one KV group',size=(10,5))
    for ax,f,t in [(a,'n','Assigned banks'),(b,'active_banks','Banks with valid pages')]:
        heat(ax,z,'G','length',f,t)
    close(6,'bank_policy',z)
    z=read('context_policy')
    a,b=panels('07    Selected temporal width  /  L = 128, 16 B/cycle')
    for ax,(k,y) in zip((a,b),z.groupby('max_heads')):heat(ax,y,'G','supply','mode',f'T{k} capacity')
    close(7,'temporal',z)
    x=m.query('length==512 and hkv==4 and method in ["M0","M1","M2","Proposed"]')
    z=read('bank_allocation').merge(x[['id','method']],on='id')
    z['KiB']=z.read_B/1024
    y=z.groupby(['method','bg']).KiB.sum().reset_index()
    a,b=panels('08    Read distribution  /  GQA-8, L = 512',size=(14,4))
    heat(a,z,'method','bank','KiB','Bank traffic in KiB',limit=16)
    heat(b,y,'method','bg','KiB','BG traffic in KiB')
    close(8,'utilization',z)
    z=read('sharing_ratio_sensitivity')
    a,b,c=panels('09    KV scans and transfers  /  single group and complete layer',3,size=(16,5.5))
    z['logical_KiB']=z.logical_reads/1024
    z['physical_KiB']=z.read_bytes/1024
    heat(a,z,'G','mode','logical_KiB','G × T, L = 256  ·  logical KiB')
    heat(b,z,'G','mode','physical_KiB','G × T, L = 256  ·  physical KiB')
    y=m[m.length==512].copy()
    y['physical_KiB']=y.read_bytes/1024
    heat(c,y,'method','G','physical_KiB','Full layer, L = 512  ·  physical KiB')
    close(9,'traffic',pd.concat([z,y]))
    z=read('supply_choices')
    pair(10,'supply','Fastest measured bank and mode combination  /  G = 8, L = 256',z,'link','supply',
        [('cycles','Final completion','Cycles'),('n','Bank count','Banks'),('mode','Temporal reuse','Heads')])
    z=read('reduction_sensitivity').query('mode==8 and bg==(n+3)//4')
    pair(11,'reduction','Reduction placement  /  T8, L = 512',z,'n','design',
        [('tail','Exposed tail','Cycles'),('pch_state_physical','PCH state traffic','Bytes'),('increment','Coupled minus local','Cycles')])
    z=read('sequence_length_sensitivity')
    a,b=panels('12    Short boundaries through 131,072 tokens  /  one G = 4 group',size=(13,4.5))
    y=z.pivot(index='length',columns='method',values='cycles')
    for k in y:a.plot(y.index,y[k],marker='.',label=k)
    a.set(xscale='log',yscale='log',title='Full simulation',xlabel='Tokens',ylabel='Cycles')
    a.legend(frameon=False)
    b.bar(y.index.astype(str),y.M0/y.Proposed)
    b.axhline(1,color=COLORS[1],lw=1)
    b.tick_params(axis='x',rotation=65)
    b.set(title='Benefit relative to fixed striping',ylabel='M0 / proposed')
    close(12,'length',z)
    z=read('attention_type_comparison').sort_values('G')
    z=z.merge(m[['length','G','method','consumed_bw','overhead_ratio','useful']],left_on=['length','G','best'],right_on=['length','G','method'])
    a,b,c=panels('13    Best measured deployment among the nine policies  /  L = 512',3,size=(15,4.2))
    y=z[z.length==512].copy()
    y['Kcycles']=y.best_cycles/1000
    bars(a,y,['best_n','best_bg','best_mode'],['Banks','BGs','T'],'Per-group configuration','Count','G')
    bars(b,y,['Kcycles'],['Best cycles / 1,000'],'Final layer time','Thousand cycles','G')
    bars(c,y,['useful','overhead_ratio'],['Useful MAC','Increment / total'],'Resource pressure','Fraction','G')
    close(13,'adaptation',z)
    z=read('context_capacity_sensitivity').query('G==8 and mode==max_heads').copy()
    y=read('iso_running')
    a,b,c=panels('14    T4 and T8 hardware  /  single stream and equal running-state budget',3,size=(14,4))
    bars(a,z,['cycles'],['L = 128'],'Single stream','Cycles','max_heads')
    bars(b,z.assign(KiB=z.hw_storage_B/1024),['KiB'],['Total storage'],'Provisioned PCH','KiB','max_heads')
    bars(c,y,['batch'],['16,640 B per bank'],'Concurrent requests','Streams','max_heads')
    close(14,'capacity',pd.concat([z,y]))
    stream=read('multistream_mapping')
    z=stream[stream.scenario=='mixed'].copy()
    z['rate']=1e6*z.throughput
    pair(15,'throughput','Mixed lengths  /  simultaneous release',z,'batch','method',
        [('rate','Throughput','Requests per million cycles'),('mean_latency','Mean latency','Cycles')])
    z=stream[stream.method=='interleaved']
    pair(16,'balance','Interleaved dispatch  /  physical contention',z,'batch','scenario',
        [('imbalance','Peak / mean MAC load','Ratio'),('fairness','Jain index of inverse latencies','Jain index')])
    x=read('layout_mapping_comparison')
    z=read('decode').query('kind=="layout"').copy()
    z['KiB']=np.where(z.layout=='D',z.slots*4,z.gather/1024)
    z['config']=z.layout+' / '+z.banks.astype(str)+' bank'
    a,b,c=panels('17    Static reads and four decode steps  /  buffer sizes per bank',3,size=(15,4.2))
    lines(a,x,'n','cycles','layout','Prefilled, L = 129','Cycles','Banks')
    for ax,(batch,y) in zip((b,c),z.groupby('batch')):
        lines(ax,y,'KiB','total','config',f'Decode with {batch} stream'+('s' if batch>1 else ''),'Cycles','KiB')
    close(17,'layout',pd.concat([x,z]))
    z=read('migration_cost')
    a,b=panels('18    Placement changes at L = 95  /  four steps including final drain')
    bars(a,z,['attention','append','migration','drain'],['Attention','Append','Copy','Drain'],'End to end','Cycles','action',True)
    bars(b,z.assign(read=z.moved/1024,write=z.moved/1024),['read','write'],['Read','Write'],'Migration traffic','KiB','action',True)
    close(18,'migration',z)
    z=read('mapping_ablation')
    z['speedup']=z.groupby(['length','G']).cycles.transform('first')/z.cycles
    compare(19,'ablation','Ablation  /  speedup over compute-only A0',z,'speedup','.3f')
    z=read('oracle_comparison')
    z['pct']=100*z.gap
    a,b=panels('20    Finite candidate oracle  /  one KV group, L = 65')
    heat(a,z,'hq','banks','pct','Selected gap in percent','.2f')
    heat(b,z,'hq','banks','candidate_count','Simulated candidate plans')
    close(20,'oracle',z)
    z=read('cost_model_accuracy')
    y=read('prediction_summary')
    a,b,c=panels('21    Prediction and ranking  /  disjoint sequence lengths',3,size=(14,4.4))
    for k,x in z.groupby('split'):
        a.scatter(x.cycles,x.predicted,s=12,alpha=.6,label=k)
        b.step(np.sort(x.relative_error)*100,np.arange(1,len(x)+1)/len(x),label=k)
    a.plot([z.cycles.min(),z.cycles.max()],[z.cycles.min(),z.cycles.max()],color=INK,ls=':')
    a.set(xscale='log',yscale='log',xlabel='Simulated cycles',ylabel='Predicted cycles',title='Cycle estimates')
    a.legend(frameon=False,fontsize=8)
    b.set(title='Absolute relative error',xlabel='Error (%)',ylabel='Empirical CDF')
    bars(c,y,['spearman','top3'],['Spearman','Top-3 hit'],'Within-cohort ranking','Score','split')
    close(21,'prediction',z.merge(y,on='split',suffixes=('','_summary')))
    z=read('algorithm_overhead').query('axis=="main"').copy()
    z['ms']=z.search_ns/1e6
    y=z.groupby('method',sort=False)[['ms','candidate_count','decision_ns']].median().reset_index()
    ax=panels('22    Host time  /  median over twelve full-layer cases',3,size=(14,4.4))
    for a,key,title,unit in zip(ax,['ms','candidate_count','decision_ns'],['Search','Candidate count','Scheduler rule'],['ms','Plans','ns']):
        a.barh(y.method,y[key])
        a.set(title=title,xlabel=unit)
        if key!='decision_ns':a.set_xscale('log')
    close(22,'overhead',z)
    z=read('pareto')
    ax=panels('23    Measured completion and parameterized area  /  middle SRAM weight')
    for a,(key,x) in zip(ax,z.groupby('case')):
        for tag,g in x.groupby(['design','layout','dual','max_heads']):
            a.scatter(g.proxy,g.cycles,label=f'{tag[0]} {tag[1]} T{tag[3]}'+(' dual' if tag[2] else ''),s=40)
        line=x[x.pareto].sort_values('proxy')
        a.plot(line.proxy,line.cycles,ls=':',color=INK)
        a.set(title='Temporal capacity' if key=='context' else 'Layout and reduction paths',xlabel='Area proxy',ylabel='Cycles')
        a.legend(frameon=False,fontsize=8)
    close(23,'pareto',z)
    z=read('representative_models').query('method in ["M3","M6","Greedy","Proposed"]').copy()
    z['ratio']=z.groupby(['model','length']).cycles.transform('min')/z.cycles
    compare(24,'models','Model shapes with synthetic tokens  /  best time divided by policy time',z,'ratio','.3f',x='model')
    z=read('decision_policy')
    a,b,c=panels('25    Deployment evidence  /  measured grids only',3,size=(15,5))
    heat(a,z[z.source=='main'],'G','length','n','S0 default banks per group')
    heat(b,z[z.source=='topology'],'G','supply','n','Fastest tested banks at L = 128')
    heat(c,z[z.source=='capacity'],'G','budget_KiB','n','Feasible search result, L = 512')
    close(25,'policy',z)
