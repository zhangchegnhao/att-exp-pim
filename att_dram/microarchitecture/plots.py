"""Figures use only persisted raw tables and traces. Sidecars retain plotted rows."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .model import STALLS

COLORS = ['#006a73','#d06b2d','#4959a3','#99406b','#65934a','#413764','#c89e3c',
          '#5889ad','#6f7a83','#ae5344','#666099','#56885d','#333333']
INK = '#152f42'


def plot(root,spec):
    v,h = spec['matrix'],spec['hardware']
    g,bw,r = v['baseline_group'],h['bw'],v['max_active']
    core = ['F1',f'T{r}',f'S{r}']
    plt.rcParams.update({'axes.prop_cycle':plt.cycler(color=COLORS),'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#8997a5','axes.titleweight':'bold',
        'axes.titlelocation':'left','font.size':10,'text.color':INK,'axes.labelcolor':'#253f52',
        'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,'svg.hashsalt':'att01'})

    def read(key):
        return pd.read_csv(root/'raw'/(key+'.csv'))

    def panels(title,cols=1,rows=1,size=(10.4,4.4)):
        fig,axes = plt.subplots(rows,cols,figsize=size,squeeze=False,layout='constrained')
        fig.suptitle(title,fontsize=15,fontweight='bold',color=INK)
        return axes.flatten()

    def save(name,data):
        p = root/'figures'/name
        data.to_csv(p.with_suffix('.csv'),index=False)
        fig = plt.gcf()
        for ext in ('png','svg'):
            fig.savefig(p.with_suffix('.'+ext),dpi=165,metadata={'Date':None} if ext=='svg' else {})
        plt.close(fig)

    def lines(ax,df,x,y,title,unit,order=core):
        for m in order:
            a = df[df['mode']==m].sort_values(x)
            ax.plot(a[x].astype(str),a[y],marker='o',ms=4.5,lw=2,label=m)
        ax.set_title(title,fontsize=11)
        ax.set_ylabel(unit)
        ax.legend(frameon=False,fontsize=9)

    base = read('pu_performance')
    base = base[base['mode'].isin(core)].copy()
    a = base[base.g==g].set_index('mode').loc[core].reset_index()
    tail = read('sequence_length_sensitivity').query("variant=='length' and length==1")
    axes = panels('01    KV traffic per group   /   Useful payload and bus transfers',2)
    for m,ls,color in [('F1','-',COLORS[0]),(core[1],'-',COLORS[1]),(core[2],'--',COLORS[2])]:
        z = base[base['mode']==m]
        axes[0].plot(z.g.astype(str),z.useful_kv_bytes/1024,ls,marker='o',color=color,label=m)
    axes[0].set(title='Full block  ·  useful = transferred',xlabel='Sharing ratio G',ylabel='KiB (log scale)',yscale='log')
    axes[0].legend(frameon=False)
    for i,k in enumerate(['useful_kv_bytes','transferred_kv_bytes']):
        axes[1].bar(np.arange(len(tail))+(i-.5)*.36,tail[k]/1024,.36,label=['Useful','Transferred'][i])
    axes[1].set_xticks(range(len(tail)),tail['mode'])
    axes[1].set(title='One valid token  ·  G = 4',ylabel='KiB')
    axes[1].legend(frameon=False)
    save('fig01_traffic',pd.concat([base,tail]))

    axes = panels('02    PU work per KV group   /   QK and PV only',2)
    for k in ['qk_cycles','pv_cycles']:
        axes[0].bar(core,a[k],bottom=0 if k=='qk_cycles' else a.qk_cycles,label=k[:2].upper())
    axes[0].legend(frameon=False)
    axes[0].set(title=f'G = {g}  ·  {bw} B/cycle',ylabel='Cycles',ylim=(0,a.total_cycles.max()*1.17))
    for i,y in enumerate(a.total_cycles):
        axes[0].text(i,y,f'{y:,}',ha='center',va='bottom')
    lines(axes[1],base,'g','total_cycles','Total PU cycles by G','Cycles (log scale)')
    axes[1].set(yscale='log',xlabel='Sharing ratio G')
    save('fig02_cycles',base)

    ax, = panels('03    Useful MAC utilization   /   Fixed lane budget')
    x = np.arange(len(v['ratios']))
    for i,m in enumerate(core):
        ax.bar(x+(i-1)*.25,base[base['mode']==m].utilization,.25,label=m)
    ax.set_xticks(x,[f'{k}\n{t}' for k,t in zip(v['ratios'],base[base['mode']=='F1'].attention)])
    ax.set(ylim=(0,1.18),ylabel='Useful MACs / available lane cycles',xlabel='Sharing ratio G')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=3,frameon=False)
    save('fig03_utilization',base)

    data = read('bandwidth_sensitivity')
    data = data[data['mode'].isin(core)]
    axes = panels('04    Bandwidth and read latency   /   GQA-4',2)
    lines(axes[0],data[data.latency==h['latency']],'bw','total_cycles','Fixed request latency','PU cycles')
    axes[0].set_xlabel('Effective bandwidth (B/cycle)')
    lines(axes[1],data[data.bw==data.bw.max()],'latency','total_cycles','Highest bandwidth','PU cycles')
    axes[1].set_xlabel('Read latency (cycles)')
    save('fig04_bandwidth',data)

    data = read('accumulator_sensitivity')
    axes = panels('05    Accumulator feedback   /   32 B per cycle, GQA-4',2,2,(10.4,6.8))
    for ax,(name,title) in zip(axes,[('direct','One dot per head'),('independent','Independent dots'),
                                     ('partial','Interleaved partial sums'),('deep_window','Wider latch window')]):
        lines(ax,data[data.variant==name],'feedback','total_cycles',title,'PU cycles')
        ax.set_xlabel('Feedback latency (cycles)')
        ax.set_ylim(0,data.total_cycles.max()*1.12)
    save('fig05_feedback',data)

    ax, = panels('06    Exclusive cycle attribution   /   GQA-4')
    bottom = np.zeros(len(a))
    for k in ['issues',*STALLS]:
        if not a[k].sum():
            continue
        ax.barh(core,a[k],left=bottom,label=k.replace('_',' ').title(),height=.52)
        bottom += a[k].to_numpy()
    ax.legend(frameon=False,ncol=1,loc='center left',bbox_to_anchor=(1,.5))
    ax.set_xlabel('Cycles  ·  QK + PV')
    ax.invert_yaxis()
    save('fig06_stalls',a)

    data = read('reuse_degree_sensitivity').query('pu!="fixed"')
    axes = panels('07    Reuse degree   /   Eight queries sharing one KV head',3,size=(11.7,4.3))
    for ax,(x,y,unit) in zip(axes,[(min(v['bandwidths']),'total_cycles','PU cycles'),
                                 (bw,'total_cycles','PU cycles'),(bw,'kv_words','Physical word reads')]):
        for p in ('temporal','spatial'):
            z=data[(data.bw==x)&(data.pu==p)]
            ax.plot(z.reuse.astype(str),z[y],marker='o',label=p.title())
        ax.set(title=f'{x} B/cycle',xlabel='Reuse degree R',ylabel=unit)
        ax.legend(frameon=False)
    save('fig07_reuse',data)

    data = read('mac_lane_sensitivity')
    axes = panels('08    Lane scaling   /   Interfaces held fixed or scaled explicitly',2,2,(10.4,6.8))
    for ax,(k,title) in zip(axes,[('fixed_interface','Fixed word, BW and RF'),('scaled_word','Scale word only'),
                                  ('scaled_interface','Scale word + BW'),('balanced','Scale word + BW + RF')]):
        lines(ax,data[data.variant==k],'lanes','total_cycles',title,'PU cycles')
        ax.set_xlabel('MAC lanes')
    save('fig08_lanes',data)

    axes = panels('09    Logical resources   /   Separate units, no physical area',3,2,(11.6,6))
    for ax,(k,title,unit) in zip(axes,[('multipliers','FP16 multipliers','count'),
            ('tree_adders','Tree adders','count'),('acc_adders','Accumulator adders','count'),
            ('acc_bits','Accumulator state','bits'),('pu_bits','PU + shared storage','bits'),
            ('broadcast_mux_bits','Broadcast selection','bit MUXes')]):
        ax.bar(core,a[k],color=COLORS[:3],width=.58)
        ax.set(title=title,ylabel=unit,ylim=(0,a[k].max()*1.24))
        for i,y in enumerate(a[k]):
            ax.text(i,y,f'{y:,}',va='bottom',ha='center',size=9)
    save('fig09_resources',a)

    data = read('area_sensitivity')
    data = data[data.lanes==h['lanes']]
    ax, = panels('10    Parametric efficiency   /   Hypothetical costs, no synthesis')
    order = sorted(data['mode'].unique())
    for i,m in enumerate(order):
        z = data[data['mode']==m]
        c = COLORS['FTS'.index(m[0])]
        ax.plot([i,i],[z.efficiency.min(),z.efficiency.max()],color=c,alpha=.45,lw=3)
        ax.scatter([i]*len(z),z.efficiency,color=c,s=22)
    ax.set_xticks(range(len(order)),order)
    ax.set(ylabel='Useful MAC/cycle per cost unit',xlabel='Each point represents one storage and MUX cost assumption')
    save('fig10_cost',data)

    events = [('Request',['fetch']),('Bus',['transfer']),('Ready',['ready']),('MAC',['mac']),
              ('Reduction',['reduction']),('ACC',['acc']),('Writeback',['score_write','output_write','partial_write']),
              ('RAW stall',['raw']),('Buffer stall',['buffer_read','buffer_write','backpressure','context']),
              ('Input wait',['memory','operand','fill'])]
    for m in core:
        trace = pd.read_csv(root/'traces'/(m+'.csv'))
        axes = panels(f'11    {m} event timeline   /   GQA-4, independent phase clocks',2,size=(11.7,5))
        slices=[]
        for ax,phase,event in zip(axes,['qk','pv'],['score_write','output_write']):
            d = trace[trace.phase==phase]
            width = v['timeline_cycles']
            start = max(0,int(d[d.event==event].cycle.min())-width//2)
            end = start+width
            sub = d[(d.cycle<end)&(d.cycle+d.duration>start)]
            slices.append(sub)
            for i,(label,names) in enumerate(events):
                pairs = sub[sub.event.isin(names)][['cycle','duration']].to_numpy()
                if len(pairs):
                    ax.broken_barh(pairs,(i-.32,.64),facecolors=COLORS[i],lw=0)
            ax.set_yticks(range(len(events)),[x[0] for x in events])
            ax.set(xlim=(start,end),ylim=(len(events)-.5,-.5),xlabel='Cycle',title=phase.upper()+'  ·  first final write')
        save('fig11_'+m,pd.concat(slices))

    data = read('architecture_selection')
    labels = sorted(data.recommended.unique())
    cmap = ListedColormap(['#d6eaec','#a5c9cd','#f9c398','#c8c6e6','#ddbbca'][:len(labels)])
    axes = panels('12    Mode selection   /   Simplest within 2% of minimum cycles',len(v['feedbacks']),size=(13.5,4.8))
    for ax,f in zip(axes,v['feedbacks']):
        sub = data[data.feedback==f].set_index(['g','bw'])
        matrix = [[labels.index(sub.loc[(x,b),'recommended']) for b in v['bandwidths']] for x in v['ratios']]
        ax.imshow(matrix,cmap=cmap,vmin=0,vmax=max(1,len(labels)-1),aspect='auto')
        ax.grid(False)
        for i,x in enumerate(v['ratios']):
            for j,b in enumerate(v['bandwidths']):
                a1=sub.loc[(x,b)]
                ax.text(j,i,a1.recommended+('*' if a1.uncertain else ''),va='center',ha='center',fontsize=9)
        ax.set_xticks(range(len(v['bandwidths'])),v['bandwidths'])
        ax.set_yticks(range(len(v['ratios'])),v['ratios'])
        ax.set(title=f'Feedback = {f}',xlabel='B/cycle')
    axes[0].set_ylabel('Sharing ratio G')
    plt.gcf().supxlabel('* Efficiency winner changes with cost assumptions. F1 can run as T1 on a unified Temporal PU.',fontsize=10)
    save('fig12_selection',data)
