"""ATT-EXP-02 figures. Every panel starts from a persisted raw table or trace."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLORS = ['#006a73','#d06b2d','#4959a3','#99406b','#65934a','#413764','#9d7c16','#5889ad','#6f7a83']
INK = '#152f42'
LABELS = ['A   Gather','B   Column','C   Block','D   Tile','E   Transpose']


def plot(root,spec):
    v,m,h = spec['matrix'],spec['memory'],spec['pu']
    plt.rcParams.update({'axes.prop_cycle':plt.cycler(color=COLORS),'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#8997a5','axes.titleweight':'bold',
        'axes.titlelocation':'left','font.size':10,'text.color':INK,'axes.labelcolor':'#253f52',
        'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.hashsalt':'att02'})
    def read(key):
        return pd.read_csv(root/'raw'/(key+'.csv'))
    def panels(title,n=1,size=(10.3,4.45),rows=1):
        fig,axes = plt.subplots(rows,n,figsize=size,squeeze=False,layout='constrained')
        fig.suptitle(title,fontsize=15,fontweight='bold',color=INK)
        return axes.flatten()
    def save(name,df):
        p = root/'figures'/name
        df.to_csv(p.with_suffix('.csv'),index=False)
        for ext in ('png','svg'):
            plt.gcf().savefig(p.with_suffix('.'+ext),dpi=160,metadata={'Date':None} if ext=='svg' else {})
        plt.close()
    def lines(ax,df,x,y,hue,title,unit,xlabel):
        for k,z in df.groupby(hue,sort=False):
            z=z.sort_values(x)
            ax.plot(z[x].astype(str),z[y],lw=1.9,ms=4,marker='o',label=k)
        ax.set(title=title,ylabel=unit,xlabel=xlabel)
        ax.legend(frameon=False,ncol=2,fontsize=9)
    def bars(ax,df,fields,names,title,unit):
        pos = np.arange(len(df))
        width=.78/len(fields)
        for i,(k,label) in enumerate(zip(fields,names)):
            ax.bar(pos+(i-(len(fields)-1)/2)*width,df[k],width,label=label)
        ax.set_xticks(pos,df.layout)
        ax.set(title=title,ylabel=unit)
        ax.legend(frameon=False,ncol=2,fontsize=9)
    def single(ax,z,k,title,unit):
        ax.bar(z.layout,z[k],color=COLORS[:len(z)],width=.64)
        ax.set(title=title,ylabel=unit,ylim=(0,max(z[k])*1.2))
        for i,x in enumerate(z[k]):
            ax.text(i,x,f'{x:,.0f}' if x>=100 else f'{x:.2f}',ha='center',va='bottom',fontsize=9)

    z=read('address_mapping')
    axes=panels('01    Physical V address order   /   Logical token × feature grid',5,(13.4,3.9))
    for ax,name,label in zip(axes,v['layouts'],LABELS):
        a=z[z.layout==name].pivot(index='t',columns='f',values='relative')
        im=ax.imshow(a,cmap='viridis',aspect='auto',interpolation='nearest')
        ax.grid(False)
        ax.set(title=label,xlabel='Feature')
        plt.colorbar(im,ax=ax,location='bottom',pad=.14,label='Byte offset')
    axes[0].set_ylabel('Token')
    save('fig01_addresses',z)
    a=read('layout_performance')
    axes=panels('02    Prefilled cache   /   GQA-4, one 32-token block',2)
    bars(axes[0],a,['qk_cycles','pv_cycles'],['QK','PV'],'Stage service','PU cycles')
    single(axes[1],a,'cycles','QK + PV','PU cycles')
    save('fig02_layout',a)
    dyn=read('dynamic_append')
    mix=dyn[(dyn.initial==31)&((dyn.layout.isin(['C','D'])&(dyn.strategy=='full'))|
             (dyn.layout.isin(['A','B','E'])&(dyn.strategy=='scatter')))]
    axes=panels('03    Command counts   /   Prefill 31 + decode 16, including final drain',2)
    bars(axes[0],mix,['ACT','PRE','REFab'],['ACT','PRE','REFab'],'Row operations','Commands')
    bars(axes[1],mix,['RD','WR'],['RD','WR'],'Column operations','Commands')
    save('fig03_commands',mix)
    axes=panels('04    Row buffer outcomes   /   Prefilled block',2)
    single(axes[0],a,'hit_rate','Hit fraction','Share of column requests')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    bars(axes[1],a,['miss','conflict'],['Closed row','Conflict'],'Non-hit requests','Requests')
    save('fig04_rows',a)
    axes=panels('05    Consumed bandwidth and utilization   /   Prefilled block',2)
    bars(axes[0],a,['qk_bw','pv_bw'],['QK','PV'],'Observed transfer rate','B / PU cycle')
    single(axes[1],a,'utilization','Useful lane cycles','Utilization')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    save('fig05_bandwidth',a)
    z=read('mac_tile_codesign')
    z=z[z.block==max(v['blocks'])]
    for suffix,key,title in [('cycles','cycles','QK + PV cycles'),('lanes','pv_lane_util','PV issued lane utilization'),
                             ('stall','stall_ratio','Memory wait fraction including startup')]:
        axes=panels('06    '+title+'   /   B = 128',2,(10.8,4.7))
        for ax,scaled in zip(axes,[False,True]):
            data=z[z.scaled==scaled].pivot(index='lanes',columns='tile',values=key)
            im=ax.imshow(data,cmap='YlGnBu',aspect='auto',vmin=0,vmax=z[key].max())
            ax.grid(False)
            ax.set_xticks(range(len(data.columns)),data.columns)
            ax.set_yticks(range(len(data)),data.index)
            ax.set(xlabel='V tile (tokens)',ylabel='MAC lanes',title='Scaled word, link and RF' if scaled else 'Fixed interface')
            for i,row in enumerate(data.to_numpy()):
                for j,x in enumerate(row):
                    ax.text(j,i,f'{x:,.0f}' if key=='cycles' else f'{x:.1%}',ha='center',va='center',
                        color='white' if x>z[key].max()*.59 else INK)
        save('fig06_'+suffix,z)
    z=read('compute_block_sensitivity')
    axes=panels('07    Compute block size   /   128 tokens, D layout',2)
    for ax,fields,title,unit in zip(axes,[['qk_cycles','pv_cycles'],['score_bytes','weight_bytes','system_context']],
            ['Stage cycles','Storage ledgers (overlap included)'],['PU cycles','Bytes']):
        for k in fields:
            ax.plot(z.block.astype(str),z[k],marker='o',label=k.replace('_',' '))
        ax.set(xlabel='Block size',ylabel=unit,title=title)
        ax.legend(frameon=False)
    save('fig07_block',z)
    z=dyn[(dyn.initial==31)&dyn.layout.isin(['B','C','D'])]
    axes=panels('08    Dynamic append   /   Prefill 31 + decode 16',2)
    for ax,k,title in zip(axes,['append_mean','append_p99'],['Mean visibility cost','P99 visibility cost']):
        z.pivot(index='layout',columns='strategy',values=k).plot.bar(ax=ax,rot=0,width=.76)
        ax.set(title=title,xlabel='Layout',ylabel='PU cycles')
        ax.legend(frameon=False)
    save('fig08_append',z)
    z=dyn[dyn.initial==0].copy()
    axes=panels('09    Amplification   /   Decode 16 from empty cache',2,(11.4,4.9))
    for ax,k,title in zip(axes,['read_amp','write_amp'],['DRAM read / useful demand','Physical write / useful append']):
        ax.bar(range(len(z)),z[k],color=[COLORS['ABCDE'.index(x)] for x in z.layout])
        ax.set_xticks(range(len(z)),z.layout+' / '+z.strategy,rotation=55,ha='right')
        ax.set(title=title,ylabel='Ratio')
        ax.axhline(1,ls='--',color=INK,lw=.9)
    save('fig09_amplification',z)
    z=read('multistream_buffer')
    z=z[(z.copies==1)&(z.slots==2)].copy()
    z['variant']=z.scope+' / T'+z['sub'].astype(str)
    axes=panels('10    VTB pressure   /   Two slots per allocation domain',2)
    lines(axes[0],z,'streams','cycles_per_vector','variant','Append + latest-vector probe','Cycles / vector','Active streams')
    lines(axes[1],z,'streams','spills','variant','Partial evictions','Spills','Active streams')
    save('fig10_vtb',z)
    z=read('sequence_length_sensitivity')
    axes=panels('11    Sequence length   /   Stateful command replay, no extrapolation',2,(11.7,4.8))
    for ax,zz,title in zip(axes,[z[z.length<=129],z[z.length>129]],['Boundaries','Long contexts']):
        lines(ax,zz,'length','cycles','layout',title,'PU cycles (log scale)','Sequence length')
        ax.set_yscale('log')
        ax.tick_params(axis='x',rotation=35)
    save('fig11_sequence',z)
    z=read('iso_lifecycle')
    z=z[z.g==v['group']].copy()
    z['relative']=z.total/z.groupby(['initial','steps']).total.transform('min')
    axes=panels('12    Lifecycle cost relative to fastest layout   /   GQA-4, 4 KiB limit',2,(10.7,7.1),2)
    for ax,(n,sub) in zip(axes,z.groupby('initial')):
        lines(ax,sub,'steps','relative','layout',f'Initial context {n}','Total cycles / minimum','Generated tokens')
        ax.axhline(1,color=INK,lw=.8,ls=':')
    save('fig12_amortization',z)
    z=read('temporal_mode_selection').query("layout=='D'")
    axes=panels('13    Temporal reuse under array timing   /   D layout',2,(11,7.2),2)
    for ax,(link,sub) in zip(axes,z.groupby('link')):
        lines(ax,sub,'g','utilization','mode',f'Local link {link} B/cycle','Utilization','Sharing ratio G')
        ax.set_ylim(0,1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save('fig13_modes',z)
    z=read('storage_efficiency')
    axes=panels('14    DRAM storage efficiency   /   Logical bytes divided by reservation',2,(11,4.9))
    lines(axes[0],z[(z.dim==h['dim'])&(z.length<=129)],'length','storage_efficiency','layout',
          'Short contexts','Efficiency','Sequence length')
    lines(axes[1],z[(z.dim==v['align_dim'])&(z.row_size==m['row'])],'tile','storage_efficiency','alignment',
          'Alignment stress, d = 130','Efficiency','Tile size')
    for ax in axes:
        ax.set_ylim(0,1.1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(axis='x',rotation=30)
    save('fig14_storage',z)

    cmd=pd.read_csv(root/'traces/dram_commands.csv')
    pu=pd.read_csv(root/'traces/pu_execution.csv')
    events = []
    for x in cmd.itertuples():
        if x.op in ['RD','WR']:
            events.append(('Transfer',x.start_ps/m['pu_ps'],(x.end_ps-x.start_ps)/m['pu_ps']))
        if x.op in ('ACT','PRE','REFab','request','VTB_flush'):
            events.append((x.op,x.ps/m['pu_ps'],x.duration_ps/m['pu_ps'] if x.op=='VTB_flush' else 1))
    for x in pu.itertuples():
        if x.event in ('ready','mac','memory','fill'):
            events.append(('memory' if x.event=='fill' else x.event,x.global_cycle,x.duration))
    data=pd.DataFrame(events,columns=['event','start','duration'])
    names=['ACT','PRE','REFab','request','Transfer','ready','mac','memory','VTB_flush']
    labels=['ACT','PRE','Refresh','Request','Transfer','Operand ready','MAC issue','Memory wait','VTB flush setup']
    axes=panels('15    DRAM–PU timeline   /   Append token 16, D layout',1,(12,5))
    ax=axes[0]
    lo=cmd.loc[cmd.op=='VTB_flush','ps'].min()/m['pu_ps']-100
    hi=pd.read_csv(root/'traces/dynamic_append.csv').cumulative.iloc[0]
    for i,k in enumerate(names):
        bars1=data[data.event==k][['start','duration']].to_numpy()
        if len(bars1):
            ax.broken_barh(bars1,(i-.35,.7),facecolors=COLORS[i],lw=.34,edgecolors=COLORS[i])
    ax.set_yticks(range(len(names)),labels)
    ax.set(xlim=(lo,hi),ylim=(len(labels)-.4,-.6),xlabel='PU cycle from prefill start')
    for phase in ('qk','pv'):
        x=pu[pu.phase==phase].global_cycle.min()
        ax.axvline(x,color=INK,ls=':',lw=.9)
        ax.text(x+6,-.65,phase.upper(),size=9,weight='bold')
    save('fig15_timeline',data)
    z=read('layout_selection')
    axes=panels('16    Layout selection   /   Two decode tokens after prefill',len(v['budgets']),(12.8,6.6))
    cmap=ListedColormap(['#a7d3d1','#f1ba8a','#bbc1ed','#dbb7ce','#c9dfac'])
    for ax,(budget,sub) in zip(axes,z.groupby('budget')):
        p=sub.pivot(index=['initial','g'],columns='lanes',values='selected')
        uncertain=sub.pivot(index=['initial','g'],columns='lanes',values='uncertain')
        ax.imshow([[ord(k)-65 for k in row] for row in p.to_numpy()],cmap=cmap,vmin=0,vmax=4,aspect='auto')
        ax.grid(False)
        ax.set_xticks(range(len(p.columns)),p.columns)
        ax.set_yticks(range(len(p)),[f'L={n}   G={g}' for n,g in p.index])
        for i,row in enumerate(p.to_numpy()):
            for j,x in enumerate(row):
                ax.text(j,i,x+('*' if uncertain.iloc[i,j] else ''),ha='center',va='center')
        ax.set(title=f'{budget//1024} KiB local budget',xlabel='MAC lanes')
    plt.gcf().supxlabel('* Within 2% or sensitive to proxy weights.   A Gather   B Column   C Block   D Tile   E Transpose',fontsize=10)
    save('fig16_selection',z)
