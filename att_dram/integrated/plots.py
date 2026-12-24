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
        'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.hashsalt':'att06'})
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
    m=read('overall_performance')
    led=read('hardware_resource_ledger')
    z=led[led.hw_id==m[m.method=='P0'].iloc[0].hw_id]
    a=panels('01    Att-DRAM   /   one logical pseudochannel',1,size=(11.5,4.6))[0]
    a.axis('off')
    def qty(name):return int(z[z.component==name].quantity.iloc[0])
    def bits(name):return int(z[z.component==name].width_bits.iloc[0])
    for i,(k,level,desc) in enumerate([
        ('bank','Bank',f"{qty('FP16 multiplier')} FP16 lanes   /   T1–T8\nQK → PV → local merge\n{qty('local FP32 FMA')} shared-issue FP32 FMA\nD layout   /   4 KiB VTB"),
        ('bg','Bank group',f"{bits('shared BG')} bit shared bus\nMAX + SUM × {qty('MAX')}\n{qty('EXP')} EXP lanes\nSoftmax + early gamma"),
        ('pch','Pseudochannel',f"{bits('state uplink')} bit state link\nR0   /   {qty('SRNU FMA')} SRNU FMA\nReciprocal + multiply\n{bits('output')} bit output")]):
        x=i*.34+.005
        q=z[z.level==k]
        a.add_patch(plt.Rectangle((x,.15),.30,.75,color=COLORS[i],alpha=.085))
        a.text(x+.016,.80,f"{int(q.copies.iloc[0])} × {level}",color=COLORS[i],fontsize=15,weight='bold')
        a.text(x+.016,.66,desc,fontsize=11,linespacing=1.55,va='top')
        a.text(x+.016,.21,f"{int(q.bytes_each.sum()):,} B per unit",weight='bold')
        if i<2:a.annotate('',(x+.34,.50),(x+.30,.5),arrowprops=dict(arrowstyle='->',lw=1.6,color=INK))
    a.text(.005,.02,f"Query unicast  ←  {bits('query unicast')} bit      •      {int(z.storage_B.sum()):,} B logical storage      •      500 MHz assumption")
    close(1,'architecture',z)
    z=m[m.method.isin(['B0','B1','B2','B3'])]
    ax=panels('02    Complete attention   /   baseline cycles ÷ P0 cycles',2,2,size=(11,7.4))
    for a,(k,g) in zip(ax,z.groupby('method')):
        heat(a,g,'length','G','speedup',k+'   ·   MHA → GQA → MQA','.3f')
    close(2,'overall',z)
    z=m[m.method.isin(['T1mode','T4mode','B2','B3','B4','P1','P2','P3','Barrier'])]
    ax=panels('03    Ablations   /   variant cycles ÷ P0 cycles',size=(11,5.1))
    for a,L in zip(ax,[128,4096]):heat(a,z[z.length==L],'method','G','speedup',f'{L:,} tokens','.3f')
    close(3,'ablation',z)
    z=read('sequence_length_sensitivity').query("method=='P0' and tag!='expanded'")
    ax=panels('04    Resident KV   /   128 KiB descriptor budget')
    for a,y,title in zip(ax,['cycles','gain'],['P0 completion (cycles)','M3 cycles ÷ P0 cycles']):
        a.set_xscale('log',base=2)
        for k,g in z.groupby('shape'):
            g=g.sort_values('length')
            a.plot(g.length,g[y],'.-',label=k)
        a.set(title=title,xlabel='Context length (tokens)')
        a.legend(ncol=2,fontsize=8)
    ax[0].set_yscale('log')
    close(4,'length',z)
    z=read('sharing_ratio_sensitivity')
    z=z[z.method!='T4only'].copy()
    z['gain']=z.G.map(z[z.method=='T1mode'].set_index('G').cycles)/z.cycles
    ax=panels('05    Temporal reuse   /   single KV group, 128 tokens')
    for a,y,label in zip(ax,['gain','reuse'],['Speedup over T1','MACs per physical FP16']):
        a.set_xscale('log',base=2)
        lines(a,z,'G',y,'method',label,'Ratio')
    for a in ax:a.set_xticklabels(sorted(z.G.unique()))
    close(5,'sharing',z)
    z=m[(m.length==1024)&m.method.isin(['B0','B1','B2','P0'])].copy()
    z['unique_MiB']=z.logical_B/2**20
    z['wire_MiB']=z.read_bytes/2**20
    z['scan_MiB']=z.logical_reads/2**20
    ax=panels('06    KV reads   /   1,024 tokens')
    for a,k in zip(ax,['B0','P0']):
        bars(a,z[z.method==k],['unique_MiB','scan_MiB','wire_MiB'],['Unique','Useful scans','Physical'],k,'MiB','G')
        a.set_xlabel('Sharing ratio',loc='right')
    close(6,'traffic',z)
    pair(7,'utilization','PU activity   /   1,024 tokens',z,'G','method',[('useful','Useful MACs / peak','Fraction'),('pu_busy','QK + PV occupancy','Fraction')])
    z=m[(m.method=='P0')&(m.length==1024)].copy()
    for col in ['memory_wait','local_merge_cycles','state_hold']:z[col]=z[col]/(16*z.cycles)
    z['tail_share']=z['tail']/z.cycles
    ax=panels('08    Concurrent resources   /   P0, 1,024 tokens')
    bars(ax[0],z,['memory_wait','useful','local_merge_cycles'],['Memory wait','Useful MAC','Merge'],'Bank-time fractions','Ratio','G')
    bars(ax[1],z,['softmax_active','srnu_util','state_hold','tail_share'],['Softmax MAX','SRNU','State hold','Tail'],'Independent counters · overlap allowed','Ratio','G')
    close(8,'bottlenecks',z)
    dy=read('kv_lifecycle_statistics')
    z=dy[(dy.tag=='Qwen3')&(dy.method=='P0')].copy()
    z['key']=[str(a)+'+'+str(b) for a,b in zip(z.initial,z.generated)]
    z['pre_tail']=z.attention-z['tail']
    for k in ['append','pre_tail','tail','drain']:z[k]=z[k]/z.generated
    ax=panels('09    Decode attention   /   Qwen3 shape, D, initial length + steps',size=(12,4.6))
    bars(ax[0],z,['pre_tail','tail'],['To last local','Reduction tail'],'Attention including output','Cycles / step','key',True)
    bars(ax[1],z,['append','drain'],['Append + control','Drain'],'Maintenance','Cycles / step','key',True)
    for a in ax:a.tick_params(axis='x',rotation=48,labelsize=8)
    for a in ax:a.get_legend().set_bbox_to_anchor((.5,-.23))
    close(9,'decode',z)
    z=read('multistream_throughput')
    q=z[(z.axis=='multi')&(z.budget=='fixed')&(z.method=='deployment')]
    pair(10,'throughput','Fixed hardware   /   one admitted stream, 500 MHz',q,'batch','scenario',[('rps','Throughput','Requests / s'),('max_wait','Worst wait','Cycles')])
    q=z[(z.scenario=='mixed')&z.method.isin(['fifo','balanced','deployment'])]
    ax=panels('11    Mixed requests   /   latency vs throughput')
    for a,(label,g) in zip(ax,q.groupby('budget')):
        for k,p in g.groupby('method'):
            a.plot(p.rps,p.mean_latency,'.-',label=k)
        a.legend()
        a.set(title=label.title(),xlabel='Requests / s at 500 MHz',ylabel='Mean latency (cycles)')
    close(11,'tradeoff',q)
    z=read('t4_t8_comparison').query("axis=='context' and batch==16")
    ax=panels('12    T4 and T8   /   G = 8, batch 16')
    for a,k,label in zip(ax,['cycles','hw_storage_B'],['Completion (cycles)','Logical storage (B)']):heat(a,z,'method','tag',k,label)
    close(12,'context',z)
    z=dy[dy.tag=='hot'].copy()
    z['label']=z.layout+' / '+z.slots.astype(str)
    ax=panels('13    Layout under VTB pressure   /   four streams, 16 steps')
    bars(ax[0],z,['per_step'],['Lifecycle'],'Layout / VTB slots (unused in E)','Cycles / step','label')
    bars(ax[1],z,['spills','reloads'],['Spills','Reloads'],'Write-back contention','Events','label')
    close(13,'layout',z)
    z=read('reduction_comparison').query("axis=='reduction' and length==512")
    pair(14,'reduction','Reduction   /   G = 8, L = 512',z,'n','method',
        [('cycles','Completion','Cycles'),('state_physical','State traffic','B'),('hw_storage_B','Logical storage','B')])
    z=read('bank_scaling').query("link==16 and length==512")
    ax=panels('15    Bank scaling   /   16 B per cycle per return path')
    for a,(k,g) in zip(ax,z.groupby('scope')):lines(a,g,'n','bandwidth','supply',k.replace('_',' ').title(),'Aggregate B / cycle','Banks assigned per group')
    close(15,'supply',z)
    z=m[(m.workload=='W1')&m.method.isin(['B0','B1','B2','P0'])].copy()
    z['ms']=z.cycles/500000
    ax=panels('16    Qwen3-30B-A3B shape   /   W1, one FP16 attention layer')
    for a,y,title in zip(ax,['ms','speedup'],['Simulated time (ms)','Baseline cycles ÷ P0 cycles']):
        a.set_xscale('log',base=2)
        lines(a,z,'length',y,'method',title,'')
    ax[0].set_yscale('log')
    for a in ax:a.set_xticklabels(sorted(z.length.unique()))
    close(16,'model',z)
    hw=read('hardware_summary')
    methods=['B0','B1','B2','B4','P0','P1','P2','P3']
    z=hw[hw.method.isin(methods)]
    cats=['PU','RF','KV_buffer','Softmax','Merge','SRNU','State','Controller','Interconnect']
    a=panels('17    Added area proxy   /   unitless, evidence D',1,size=(10,5.3))[0]
    bars(a,z,['area_'+k for k in cats],['VTB / Gather' if k=='KV_buffer' else k for k in cats],'One logical PCH','Proxy units','method',True)
    close(17,'area',z)
    cap=read('dram_capacity_model')
    z=cap[cap.method.isin(['Normal','B0','B2','P0','P1','P2','Lane32'])].copy()
    z['MiB']=z.capacity_pch/2**20
    ax=panels('18    Parametric capacity   /   256-row rounding, evidence D')
    for a,k,y,lab in zip(ax,'AB',['MiB','normalized_area'],['A · Available MiB / PCH','B · Area relative to DRAM']):
        lines(a,z[z.model==k],'assumed_share',y,'method',lab,'','P0 share of initial array area')
    close(18,'capacity',z)
    z=read('energy_breakdown').query("axis=='main' and dram_weight==1 and length==1024 and G==8")
    z=z[z.method.isin(methods)]
    a=panels('19    Energy proxy   /   G = 8, 1,024 tokens, evidence D',1,size=(10,5))[0]
    parts=['dram','compute','buffer','communication','control','background']
    bars(a,z,parts,parts,'Activity-weighted totals','Proxy units','method',True)
    close(19,'energy',z)
    z=m[(m.length==1024)&m.method.isin(methods)].copy()
    z['relative']=z.eff_area/z.G.map(z[z.method=='P0'].set_index('G').eff_area)
    a=panels('20    Performance per resource cost   /   area proxy D',1,size=(9,5))[0]
    heat(a,z,'method','G','relative','Relative to P0 at 1,024 tokens','.3f')
    close(20,'efficiency',z)
    z=read('performance_capacity').query("length==1024 and model=='A' and assumed_share==0.2 and G in [1,8] and fits").copy()
    z['MiB']=z.capacity_pch/2**20
    ax=panels('21    Performance and capacity   /   20% array scenario, D')
    for a,(k,g) in zip(ax,z.groupby('G')):
        g=g.sort_values('MiB')
        best=g[g.cycles==g.groupby('MiB').cycles.transform('min')]
        best=best[best.cycles==best.cycles[::-1].cummin()[::-1]].drop_duplicates('MiB')
        a.scatter(g.MiB,g.rps,color=COLORS[2],label='Feasible',s=40)
        a.plot(best.MiB,best.rps,'o-',color=COLORS[1],label='2D frontier')
        for u in best.itertuples():a.annotate(u.method,(u.MiB,u.rps),xytext=(3,6),textcoords='offset points',fontsize=8)
        a.margins(y=.18)
        a.set(title=f'G = {k}  ·  1,024 tokens',xlabel='Estimated MiB / PCH',ylabel='Requests / s')
        a.legend(fontsize=8)
    close(21,'pareto',z)
    z=read('mapping_generalization')
    z=z[z.tag.isna()&z.G.isin([8,32])]
    ax=panels('23    Unseen lengths   /   M3 cycles ÷ mapping cycles')
    for a,(k,g) in zip(ax,z.groupby('G')):
        a.set_xscale('log',base=2)
        lines(a,g,'length','gain_vs_M3','method',f'G = {k}','Speedup')
    for a in ax:a.set_xticklabels(sorted(z.length.unique()))
    close(23,'mapping',z)
    z=read('multi_pch').query('bw==16')
    pair(24,'cluster','Head partition   /   parametric scope C, 16 B per cycle',z,'pch_count','length',
        [('speedup','Speedup over one PCH','Ratio'),('efficiency','Parallel efficiency','Fraction')])
    z=read('architecture_selection')
    a=panels('25    Design review   /   simulation candidate',1,size=(11,6.4))[0]
    a.axis('off')
    for x,k in zip([.01,.25,.61],['DECISION','SELECTION','EVIDENCE']):
        a.text(x,.93,k,weight='bold',color=COLORS[0])
    for i,r in enumerate(z.itertuples()):
        y=.857-i*.078
        if i%2==0:a.add_patch(plt.Rectangle((0,y-.022),1,.068,color='#eef4f6'))
        for x,k in zip([.01,.25,.61],[r.item,r.choice,r.support]):a.text(x,y,k,fontsize=10)
    close(25,'design',z)
