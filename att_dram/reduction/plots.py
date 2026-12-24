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
        'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.hashsalt':'att04'})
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
            ax.plot(z[x].astype(str),z[y],marker='o',lw=1.8,ms=4,label=k)
        ax.set(xlabel=lab or x.replace('_',' ').title(),ylabel=unit,title=title)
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
    def pair(i,k,title,df,x,hue,fields):
        ax=panels(f'{i:02}    '+title)
        for a,(y,lab,unit) in zip(ax,fields):
            lines(a,df,x,y,hue,lab,unit)
        close(i,k,df)
    total=('T_coupled','Attention completion','cycles')
    tail=('tail','Reduction tail','cycles')
    inc=('Incremental_Reduction_Overhead','Increment over local control','cycles')
    arch=read('reduction_architecture')
    core=arch[arch.participants==16].sort_values('design')
    ax=panels('01    State paths   /   GQA-4, 16 banks, counts per head',1,size=(11,5))[0]
    ax.axis('off')
    for i,r in enumerate(core.itertuples()):
        y=.82-i*.22
        ax.text(.01,y,r.design,color=COLORS[i],weight='bold',fontsize=13,va='center')
        route=['16 bank states',('Pass through' if i==0 else ('BG array' if i==1 else 'Bank tree')+
                f'  /  {r.bg_merges//r.heads} merges'),
                ('Bank tree' if i==2 else 'SRNU')+f'  /  {r.pch_merges//r.heads} merges','PCH normalize']
        for j,label in enumerate(route):
            x=[.15,.39,.66,.91][j]
            ax.text(x,y,label,ha='center',va='center',fontsize=10,
                    bbox=dict(boxstyle='round,pad=.7',facecolor=COLORS[i]+'15',edgecolor=COLORS[i]))
            if j:
                start,end=[(.222,.294),(.485,.565),(.76,.836)][j-1]
                ax.annotate('',(end,y),(start,y),arrowprops=dict(arrowstyle='->',color=COLORS[i]))
    close(1,'architecture',core)
    pair(2,'comparison','Architecture comparison   /   GQA-4, 1,024 tokens',arch,'participants','design',[total,inc])
    z=read('reduction_topology').query('design=="R3" and group==8')
    pair(3,'topology','Within-BG pairing and start policy   /   R3, G = 8',z,'tree','start_rule',[tail,('depth','Longest merge chain','merges')])
    ax=panels('04    Routed state traffic   /   four heads, 16 banks')
    bars(ax[0],core,['bank_bank','bank_bg','inter_bg','bg_pch'],['Bank pair','Bank / gateway','Across BGs','Into PCH'],'Hop payload','bytes',stack=True)
    bars(ax[1],core,['state_physical','transfer_bytes'],['Physical hops','Logical transfers'],'Aligned wire volume vs. logical sends','bytes')
    close(4,'traffic',core)
    ops=['LOCAL_STATE_READY','STATE_TRANSFER_START','REDUCTION_EXP','REDUCTION_FMA_ISSUE','REDUCTION_WRITEBACK','NORMALIZATION_START','OUTPUT_PACKET']
    z=read('joint_events','traces')
    z=z[z.event.isin(ops)&(z['head']==7)].copy()
    z['span']=z.duration.fillna(1)
    a=panels('05    Final query head   /   R3, G = 8, 512 tokens',1,size=(11,4.8))[0]
    for i,op in enumerate(ops):
        part=z[z.event==op]
        a.barh(i,part.span,left=part.cycle,color=COLORS[i],height=.6)
        if i in (0,2):
            a.scatter(part.cycle,[i]*len(part),s=18,c=COLORS[i])
    a.set_yticks(range(len(ops)),['Local ready','State link','Gamma EXP','FMA issue','Writeback','Normalize','Output'])
    a.invert_yaxis()
    a.set_xlim(z.cycle.min()-30,(z.cycle+z.span).max()+30)
    a.set_xlabel('PU cycle    /    simultaneous operations on different resources share a row')
    close(5,'timeline',z)
    z=read('state_arrival_imbalance')
    z=z[z.tree.isin(['binary','ready'])].copy()
    z['policy']=z.tree+' / '+z.start_rule
    pair(6,'imbalance','Controlled skew   /   4 banks, one head, Level 1',z,'arrival_spread','policy',[total,tail])
    pair(7,'bg_bus','BG link width   /   per physical link, R3',read('bg_bus_sensitivity'),'bus','network',[total,('bg_wait','Shared link wait','packet-cycles')])
    pair(8,'pch_bus','PCH bandwidth   /   candidate link widths in bits',read('pch_bus_sensitivity'),'pch','design',[total,('pch_wait','PCH link wait','packet-cycles')])
    pair(9,'srnu','Shared SRNU width   /   G = 8, 512 tokens',read('srnu_lane_sensitivity').query('group==8'),'srnu','design',[total,('srnu_util','FMA lane utilization','fraction')])
    z=read('stream_priority')
    z['pairing']=z.design+' / '+z.arch
    pair(10,'pu_contention','Remote merge and PU contention   /   four streams',z,'priority','pairing',[('issue_stall','Issue blocked by reduction','bank-cycles'),('next_request_delay','Largest shift to next request','cycles')])
    z=read('bank_fma_sensitivity')
    z['pairing']=z.design+' / '+z.arch
    pair(11,'smu','Shared issue A and independent SMU D   /   G = 8',z,'fma','pairing',[total,('state_hold','Running page blocked','bank-cycles')])
    pair(12,'gamma','Cross-level gamma service   /   G = 8, 1,024 tokens',read('gamma_sharing'),'gamma_mode','design',[inc,('gamma_wire','Gamma and scalar traffic','wire bytes')])
    z=read('state_buffer_sensitivity').query('not reuse_page and send==2 and fifo==4')
    ax=panels('13    Bounded state storage   /   R3, active heads in legend',3,size=(12.4,4.4))
    for a,x,y,title in zip(ax,['remote','remote','pcontexts'],['average_residency','remote_wait','pcontext_wait'],
                           ['Mean bank residency','Receive slot wait','PCH context wait']):
        lines(a,z[z.pcontexts==4] if x=='remote' else z[z.remote==2],x,y,'active',title,'cycles')
    close(13,'state_buffer',z)
    z=read('sequence_length_sensitivity').sort_values('length')
    ax=panels('14    Exposed cost with sequence length   /   R3, GQA-4')
    for a,keys in zip(ax,[['tail','Incremental_Reduction_Overhead'],['Reduction_Overhead_Ratio']]):
        for k in keys:
            a.plot(z.length,z[k],marker='o',ms=4,label=k.replace('_',' '))
        a.set_xscale('log',base=2)
        a.set(xlabel='tokens',ylabel='cycles' if len(keys)>1 else 'fraction of completion')
        a.legend(frameon=False,fontsize=8)
    ax[1].yaxis.set_major_formatter(PercentFormatter(1))
    close(14,'length',z)
    z=read('attention_type_comparison')
    ax=panels('15    Sharing ratio G   /   128 tokens, fixed group order')
    for a,df,y,title in zip(ax,[z[z.kv_groups==1],z[z.heads==64]],['overhead_per_head','T_coupled'],['Single KV group, increment per head','All 64 query heads']):
        a.bar(df.group.astype(str),df[y],color=COLORS[0])
        a.set(xlabel='G',ylabel='cycles',title=title)
    close(15,'attention',z)
    z=read('t4_t8_reduction')
    z['mode']=z.arch+' / T'+z.active.astype(str)
    ax=panels('16    T4 and T8   /   KV reuse and queue pressure',3,size=(12.5,4.2))
    for a,k,label,u in zip(ax,['T_coupled','tail','credit_stall'],['Completion','Tail','Credit waits'],['cycles','cycles','request-cycles']):
        lines(a,z,'group',k,'mode',label,u)
    close(16,'temporal',z)
    z=read('multistream_reduction').query('arch=="A"').copy()
    z['rate']=z.throughput*1e6
    ax=panels('17    Request concurrency   /   A, R3, four assigned banks',3,size=(13,4.6))
    for a,k,title,u in zip(ax,['rate','average_residency','fairness'],['Throughput','Mean state residency','Jain fairness'],['requests / M cycles','cycles','index']):
        lines(a,z,'streams',k,'pattern',title,u)
    close(17,'streams',z)
    z=read('selection_grid').query('participants==16 and group==8 and bus==128')
    ax=panels('18    Accumulated waits   /   categories can overlap')
    bars(ax[0],z,['bus_stall','credit_stall','merge_gamma_wait'],['Links','Credits','Gamma'],'Transfers and prerequisites','request-cycles')
    bars(ax[1],z,['root_wait','pch_queue_wait','issue_stall','state_hold'],['Root','PCH issue','PU issue','Held page'],'Shared resources','task or bank-cycles')
    close(18,'waits',z)
    ax=panels('19    PCH resources   /   baseline capacities',3,size=(12,4.3))
    bars(ax[0],core,['bank_fma','bg_fma','pch_fma'],['Bank','BG','PCH'],'FP32 arithmetic','lanes',stack=True)
    bars(ax[1],core,['bank_tx_B','bank_rx_B','additional_B'],['Bank TX','Bank RX','All added'],'Storage','bytes')
    bars(ax[2],core,['network_bits','mux_bits'],['Links','MUX'],'Data path width','bits')
    close(19,'hardware',core)
    z=read('pareto')
    a=panels('20    Performance and resource proxy   /   A, T4, G = 8, 512 tokens',1,size=(10,4.8))[0]
    for k,u in z.groupby('design'):
        a.scatter(u.proxy,u.T_coupled,label=k,alpha=.7,s=32)
    u=z[z.pareto].sort_values('proxy')
    a.plot(u.proxy,u.T_coupled,ls='--',color=INK,marker='o',mfc='none',ms=10,label='Frontier')
    a.set(xlabel='Dimensionless resource proxy',ylabel='completion cycles')
    a.legend(frameon=False,ncol=3)
    close(20,'pareto',z)
    z=read('architecture_selection')
    ax=panels('21    Lowest proxy within 2% of best feasible time',3,size=(12,5.6))
    from matplotlib.colors import ListedColormap
    for a,(k,u) in zip(ax,z.groupby('budget_fma')):
        g=u.pivot(index=['participants','group'],columns='bus',values='design')
        a.grid(False)
        a.imshow(np.array([[int(code[1]) for code in row] for row in g.to_numpy()]),aspect='auto',cmap=ListedColormap(COLORS[:4]),vmin=0,vmax=3)
        a.set_xticks(range(len(g.columns)),g.columns)
        a.set_yticks(range(len(g)),[f'{b} / {h}' for b,h in g.index])
        a.set(title=f'Added FMA budget   {k}',xlabel='BG link bits',ylabel='banks / heads')
        for (i,j),val in np.ndenumerate(g.to_numpy()):
            a.text(j,i,val,ha='center',va='center',color='white',weight='bold')
    close(21,'selection',z)
    ax=panels('22    Completion milestones   /   GQA-4, 16 banks, 1,024 tokens')
    bars(ax[0],core,['T_last_local_state','tail'],['Through last local','Tail'],'Scoped completion','cycles',stack=True)
    bars(ax[1],core,['exposed_bg','exposed_pch','exposed_norm'],['BG','PCH','Normalize + output'],'Non-overlapping tail intervals','cycles',stack=True)
    close(22,'breakdown',core)
