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
        'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.hashsalt':'att03'})
    def read(key,src='raw'):
        return pd.read_csv(d/src/(key+'.csv'))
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
    def bars(ax,z,keys,names,title,unit,x='arch',stack=False):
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
    def heat(ax,z,x,y,k,title,pct=False):
        g=z.pivot(index=y,columns=x,values=k)
        im=ax.imshow(g,aspect='auto',cmap='YlGnBu')
        ax.grid(False)
        ax.set_xticks(range(len(g.columns)),g.columns)
        ax.set_yticks(range(len(g)),g.index)
        ax.set(title=title,xlabel=x.upper()+' lanes',ylabel='FMA lanes' if y=='fma' else 'Queue entries')
        for i,row in enumerate(g.to_numpy()):
            for j,v in enumerate(row):
                ax.text(j,i,f'{v:.1%}' if pct else f'{v:,.0f}',ha='center',va='center',
                          color='white' if im.norm(v)>.59 else INK)
    core=read('architecture_comparison')
    ax=panels('01    Four architectures   /   GQA-4, 1,024 tokens, layout E')
    for a,k,label in zip(ax,['acg','useful'],['ACG completion cycles','Useful MAC utilization']):
        a.bar(core.arch,core[k],width=.68,color=COLORS[:4])
        for x,y in zip(core.arch,core[k]):
            a.text(x,y,f'{y:,.0f}' if k=='acg' else f'{y:.2%}',ha='center',va='bottom')
        a.set(ylim=(0,1.16*core[k].max()),title=label)
    ax[1].yaxis.set_major_formatter(PercentFormatter(1))
    save('01_architecture',core)
    ax=panels('02    Resource occupancy   /   Concurrent intervals are counted separately')
    bars(ax[0],core,['qk','pv'],['QK','PV'],'PU reservations','Bank cycles')
    bars(ax[1],core,['soft_cycles','smu','hidden'],['BG Softmax union','SMU sum','SMU ∩ PU'],'Overlap','Resource cycles')
    save('02_stages',core)
    a=panels('03    Shared timeline   /   First 257 tokens, four banks, four heads',1,3,(13,10))
    frames=[]
    for ax,arch in zip(a,'ABD'):
        z=read('timeline_'+arch,'traces')
        z=z[z.event.isin(['QK','PV','SMU_START','SOFTMAX_START','SOFTMAX_COMPLETE'])].copy()
        z['arch']=arch
        keys=['bank','block','head']
        ends=z[z.event=='SOFTMAX_COMPLETE'].set_index(keys).cycle
        z=z[z.event!='SOFTMAX_COMPLETE'].copy()
        z.loc[z.event=='SOFTMAX_START','duration']=[ends[x.bank,x.block,x.head]-x.cycle for x in
            z[z.event=='SOFTMAX_START'].itertuples()]
        frames.append(z)
        for t,name,color in zip(['QK','PV','SOFTMAX_START','SMU_START'],['QK','PV','Softmax','Merge / init'],COLORS):
            sub=z[z.event==t]
            for i,x in enumerate(sub.itertuples()):
                y=3*x.bank+(1 if t=='SOFTMAX_START' else 2 if t=='SMU_START' else 0)
                head=x.head if x.head>=0 else 0
                ax.broken_barh([(x.cycle,x.duration)],(y-.38,.76),facecolors=color,
                    alpha=1-.13*head,label=name if i==0 else None)
        ax.set_yticks([0,3,6,9],['Bank '+str(x) for x in range(4)])
        ax.set_ylim(11.6,-.6)
        ax.set(title=arch+'    PU / Softmax / SMU per bank',xlabel='PU cycle')
        ax.legend(ncol=4,loc='upper right',bbox_to_anchor=(1,1.16),frameon=False,fontsize=8)
    save('03_timeline',pd.concat(frames))
    z=read('smu_lane_sensitivity').query('state_width==32')
    ax=panels('04    FP32 merge width   /   32 B state ports',3,size=(13.3,4.5))
    for a,k,title,unit in zip(ax,['acg','exposed','fma_util'],['Completion','Unhidden SMU time','FMA use'],
                               ['ACG cycles','Bank cycles','Utilization']):
        lines(a,z,'fma',k,'arch',title,unit,'FMA lanes')
    save('04_smu',z)
    z=read('softmax_resource_sensitivity').query('scope=="bg" & reduction==4 & exp_latency==4 & exp_ii==1 & io_pages==2')
    ax=panels('05    Shared Softmax   /   Fixed reduction width and two I/O slots')
    heat(ax[0],z,'exp','queue','soft_ii','Mean launch spacing (cycles)')
    heat(ax[1],z,'exp','queue','queue_full_wait','Queue full wait (request cycles)')
    save('05_softmax',z)
    z=read('queue_arrivals','traces')
    ax=panels('06    Score bursts and queue occupancy   /   Four queue entries',1,3,(11.8,7))
    for a,(g,sub) in zip(ax,z.groupby('group')):
        y=sub[sub.event!='SOFTMAX_REQUEST']
        req=sub[sub.event=='SOFTMAX_REQUEST']
        a.step(y.cycle,y.depth,where='post',label='Queued')
        a.vlines(req.cycle,4.25,4.9,color=COLORS[1],lw=.8,label='Arrival')
        a.set(ylim=(-.2,5.1),yticks=[0,2,4],ylabel='G = '+str(g))
        a.legend(frameon=False,ncol=2,fontsize=8,loc='upper right')
    ax[-1].set_xlabel('PU cycle')
    save('06_queue',z)
    z=core.copy()
    z['supply']=z.memory+z['fill']
    z['other']=4*z.acg-z.supply-z.issues-z.merge_blocked-z.soft_wait-z.queue_stall-z.idle-z.context_full
    ax=panels('07    Bank time accounting   /   Four banks summed',2)
    bars(ax[0],z,['issues','supply','other','idle','soft_wait','queue_stall','merge_blocked','context_full'],
        ['MAC','Supply + fill','Other','Idle','Softmax','Queue','Shared merge','Context'],'Exclusive time','Bank cycles',stack=True)
    bars(ax[1],z,['queue_stall','soft_wait','merge_blocked','context_full'],['Queue','Softmax','Shared merge','Context'],
         'PU dispatch stalls','Bank cycles')
    save('07_stalls',z)
    z=read('context_depth_sensitivity').query('context_width==16 & output_ports==2')
    ax=panels('08    Live block contexts   /   Identical page port assumptions')
    for a,k,y in zip(ax,['acg','bank_bytes'],['ACG cycles','Bytes per bank']):
        lines(a,z,'contexts',k,'arch',y,y)
    save('08_context',z)
    z=read('block_size_sensitivity')
    z['path']=z.arch+' / '+z.layout
    ax=panels('09    Block size   /   Fixed 1,024 tokens, architecture / layout',2,2,(11.5,7.8))
    for a,k,y in zip(ax,['acg','first','merges','bank_bytes'],['ACG cycles','First block cycles','Merge count','Bytes per bank']):
        lines(a,z,'block',k,'path',y,y,'Tokens per block')
    save('09_block',z)
    z=read('layout_pipeline_comparison')
    ax=panels('10    KV layout under concurrency   /   History and causal decode')
    for a,steps in zip(ax,[0,4]):
        lines(a,z[z.decode==steps],'length','total','layout','Static history' if not steps else 'Prefill + 4 steps + drain',
              'Cycles (log scale)','Initial tokens')
        a.set_yscale('log')
    save('10_layout',z)
    z=read('gather_buffer_sensitivity').query('gather_ports==2')
    v=read('vtb_pipeline_statistics')
    z['mode']=z.pages.astype(str)+' / '+z.fetch
    v['mode']=v.layout+' / '+(v.gather//1024).astype(str)+' KiB'
    ax=panels('11    Gather and VTB competition   /   Page count and per-bank storage')
    lines(ax[0],z,'gather','gather_wait','mode','E, PV supply wait including fill','Bank cycles','Gather bytes')
    lines(ax[1],v,'streams','total','mode','Prefill 15 + 3 decode steps','Total cycles','Active streams')
    save('11_buffers',pd.concat([z,v]))
    z=read('gamma_generation')
    ax=panels('12    Gamma generation   /   Same two FP32 FMA lanes')
    for a,k,y in zip(ax,['acg','gamma_stall'],['ACG cycles','Head cycles after output ready']):
        lines(a,z,'gamma',k,'arch',y,y,'EXP placement')
    save('12_gamma',z)
    z=read('attention_type_comparison')
    ax=panels('13    Single KV group   /   512 tokens, T4 cap')
    lines(ax[0],z,'group','acg','arch','Completion per group','Cycles (log scale)','Query heads per KV')
    ax[0].set_yscale('log')
    lines(ax[1],z,'group','useful','arch','Useful MAC utilization','Fraction','Query heads per KV')
    save('13_heads',z)
    z=read('bg_bus_sensitivity')
    z['path']=np.where(z.duplex,'Split','Half duplex')
    ax=panels('14    Score and weight fabric   /   Equal width per direction')
    for a,k,y in zip(ax,['bus_util','soft_service'],['Fabric utilization','Arrival to weights (cycles)']):
        lines(a,z,'bus',k,'path',y,y,'Bits per bus')
    save('14_bus',z)
    z=read('sequence_length_sensitivity')
    z['speedup']=z.groupby('length').acg.transform('first')/z.acg
    ax=panels('15    Full stateful execution   /   No block extrapolation',2,size=(12,5))
    for a,k,y in zip(ax,['acg','speedup'],['ACG cycles (log scale)','Speedup vs A']):
        lines(a,z,'length',k,'arch',y,y,'Tokens')
        a.tick_params(axis='x',rotation=55,labelsize=8)
    ax[0].set_yscale('log')
    save('15_length',z)
    z=read('bank_imbalance').query("arbitration=='rr'").copy()
    z['policy']=np.where(z.sync,'Synchronous','Asynchronous')
    ax=panels('16    Bank imbalance   /   Fixed pairing, round robin',2,size=(11.8,5))
    for a,k,y in zip(ax,['acg','barrier'],['ACG cycles','Barrier bank cycles']):
        lines(a,z,'loads',k,'policy',y,y,'Blocks by bank')
        a.tick_params(axis='x',rotation=35)
    save('16_imbalance',z)
    z=core.copy()
    z['pu_storage']=z.query_rf+z.accum+z.latch+z.pu_queues+z.controller
    z['temporary']=z.weight_rf+z.scores+z.outputs+z.scalars+z.context_tags+z.gamma_registers
    ax=panels('17    Storage ledger   /   Each physical page counted once')
    bars(ax[0],z,['pu_storage','temporary','running','gather_sram'],['PU','Context','Running','Gather'],
         'Bank storage','Bytes',stack=True)
    bars(ax[1],z,['input_buffer','weight_buffer','state_buffer','request_buffer','active_tags'],
        ['Input','Output','Scalar','Queue','Tags'],'BG storage','Bytes',stack=True)
    save('17_ledger',z)
    z=read('area_sensitivity')
    ax=panels('18    Parameterized cost   /   No process calibration',3,size=(13,4.6))
    for a,(w,y) in zip(ax,z.groupby('byte_price')):
        lines(a,y,'control_price','efficiency','arch',f'Byte weight {w:g}','10⁶ / (cycles × proxy)','Concurrency cost')
    save('18_cost',z)
    z=read('bottleneck')
    z['soft_stall']=z.soft_wait+z.queue_stall
    z['merge_wait']=z.state_wait+z.context_full+z.merge_blocked
    ax=panels('19    Bottleneck map   /   Shared EXP lanes vs FP32 merge lanes',2,2,(11,8.8))
    for a,k,y in zip(ax,['acg','useful','soft_stall','merge_wait'],
                      ['ACG cycles','Useful MAC utilization','Softmax dispatch wait','State and context wait']):
        heat(a,z,'exp','fma',k,y,k=='useful')
    save('19_bottleneck',z)
    z=read('architecture_selection')
    ax=panels('20    Selection under local storage limits   /   Architecture + KV layout',3,size=(12.6,4.6))
    palette={'A':'#a7d3d1','B':'#f1ba8a','C':'#bbc1ed','D':'#dbb7ce'}
    for a,(budget,y) in zip(ax,z.groupby('budget')):
        p=y.pivot(index='group',columns='length',values='selected')
        u=y.pivot(index='group',columns='length',values='uncertain')
        for i,row in enumerate(p.to_numpy()):
            for j,x in enumerate(row):
                a.add_patch(plt.Rectangle((j-.5,i-.5),1,1,color=palette[x[0]] if pd.notna(x) else '#e9edf0'))
                a.text(j,i,x+('*' if u.iloc[i,j] else '') if pd.notna(x) else 'N/A',ha='center',va='center')
        a.set_xticks(range(len(p.columns)),p.columns)
        a.set_yticks(range(len(p)),p.index)
        a.set(xlim=(-.5,len(p.columns)-.5),ylim=(len(p)-.5,-.5),title=f'{budget//1024} KiB per bank',
              xlabel='Tokens',ylabel='Sharing ratio')
        a.grid(False)
    plt.gcf().supxlabel('* Multiple options within 2% of the fastest feasible result',fontsize=10)
    save('20_selection',z)
