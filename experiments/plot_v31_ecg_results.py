from .finish_ecg import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
C=['#1b3558','#009482','#cc6938','#6d59a5','#4185bd','#a3495e','#659345']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True,'font.size':10,'text.color':C[0]})
def charts(D,E):
    def fig(title,num=1):
        f,a=plt.subplots(1,num,figsize=(10,4.7),layout='constrained')
        f.suptitle(title,fontweight='bold',fontsize=15);return f,a
    def end(f,name):
        path=(D if int(name[:2])<=4 else E)/'figures';path.mkdir(exist_ok=True)
        f.savefig(path/(name+'.png'),dpi=155)
        plt.close(f)
    def index(d,key):return {r['case']:r for r in read(d,key)}
    x=index(D,'weight_supply_comparison');one=index(E,'resource_summary');many=index(E,'ecg_concurrency_results')
    def lookup(k,l):
        m,r,a=MODELS[k]
        return x[{'M0':f'M0_{l}','M1':f'M1_{r}_{l}','M2':f'M2_{r}_{a}_{l}'}[m]]
    lanes=[1,2,4,8,16,32,64]
    for j,title,field,scale,ylabel in [(1,'Effective weight rate','effective_weight_bandwidth',1,'Group GB/s'),(3,'MAC arithmetic utilization','mac_arithmetic_utilization',100,'Utilization (%)')]:
        f,a=fig(f'0{j}   {title}   /   four banks in one BG')
        for k,color in zip(MODELS,C):a.plot(list(map(str,lanes)),[float(lookup(k,l)[field])*scale for l in lanes],'o-',label=k,color=color)
        a.set_xlabel('MAC lanes per bank');a.set_ylabel(ylabel);a.legend(ncol=4);a.margins(y=.18)
        end(f,f'0{j}_supply')
    f,a=fig('02   Local supply and array sizing   /   M1, relative performance (%)')
    rates=[4,8,16,32,64,128]
    h=np.array([[1/int(x[f'M1_{r}_{l}']['total_cycles']) for l in lanes] for r in rates])
    h=h/h.max(axis=1)[:,None]*100
    a.grid(False);a.imshow(h,vmin=0,vmax=100,aspect='auto',cmap='GnBu')
    for (u,v),n in np.ndenumerate(h):a.text(v,u,f'{n:.1f}',ha='center',va='center',color='white' if n>69 else C[0])
    a.set_xticks(range(7),lanes);a.set_yticks(range(6),rates);a.set_xlabel('MAC lanes per bank');a.set_ylabel('B / bank / PU cycle')
    end(f,'02_matching')
    f,ax=fig('04   Input sharing   /   latency relative to private storage',2)
    for a,m in zip(ax,['M1','M2']):
        for r,color in zip([8,32,128],C):
            for mode,style in zip(['I2-Free','I3'],['o-','s--']):
                net=[16,32,64,128,256,512]
                a.plot(list(map(str,net)),[int(x[f'input_{m}_{r}_{mode}_{w}']['total_cycles'])/int(x[f'input_{m}_{r}_I0_128']['total_cycles']) for w in net],style,color=color,label=f'{mode} / {r}')
        a.set_title(m);a.set_xlabel('Shared network (B/cycle)');a.legend(ncol=2,fontsize=8);a.set_ylabel('Latency / private latency')
    end(f,'04_inputs')
    for j,title,table,pre,key,scale,label,placements in [
         (5,'Single expert latency',one,'','elapsed_time_ns',.001,'Input preloaded (us)',BASIC),
         (6,'Fixed four-bank placement',one,'','elapsed_time_ns',.001,'Input preloaded (us)',['G4','G4x2','G4x4']),
         (9,'Eight-task throughput on eight banks',many,'multi_','expert_throughput',1,'Experts per second',BASIC)]:
        f,a=fig(f'{j:02d}   {title}')
        for i,(k,color) in enumerate(zip(MODELS,C)):
            a.plot(placements,[float(table[pre+k+'_'+pl][key])*scale for pl in placements],marker=['o','s','D','^','x','+','v'][i],ls='--' if i>=4 else '-',label=k,color=color)
        a.set_ylabel(label);a.legend(ncol=4);a.margins(y=.2);a.set_xlabel('Banks per ECG and BG placement')
        end(f,f'{j:02d}_ecg')
    f,a=fig('07   Layout B traffic   /   preloaded input and 8 KiB output')
    pl=['G1','G2','G2x2','G4','G4x2','G4x4','G8']
    for i,(k,desc) in enumerate([('logical_intermediate_bytes','Logical gather'),('intra_bg_communication_bytes','BG buses incl. output'),('inter_bg_communication_bytes','Cross-BG incl. output')]):
        a.bar(np.arange(7)+.25*(i-1),[int(one['P32_'+v][k])/1024 for v in pl],width=.24,color=C[i],label=desc)
    a.set_xticks(range(7),pl);a.set_ylabel('KiB');a.legend()
    end(f,'07_traffic')
    f,ax=fig('08   Static expert residency with row-aligned allocation',2)
    caps=read(E,'ecg_capacity_results')
    for a,k,title in zip(ax,['experts_per_ecg','experts_per_8banks'],['Per ECG','Per eight banks']):
        for j,n in enumerate([1,2,4,8]):
            rr=[v for v in caps if int(v['banks_per_expert'])==n and v['layout']=='B']
            a.plot([int(r['loss_percent']) for r in rr],[int(r[k]) for r in rr],'o-',color=C[j],label='G'+str(n))
        a.set_title(title);a.set_xlabel('Capacity loss (%)');a.set_ylabel('Resident experts');a.yaxis.set_major_locator(MaxNLocator(integer=True));a.legend(ncol=2)
    end(f,'08_capacity')
    f,a=fig('10   P32   /   ECG occupation from dispatch through output')
    y=0;labels=[]
    for pl in BASIC:
        detail=json.loads((E/'cases'/f'multi_P32_{pl}.json').read_text())
        for g in detail['groups']:
            for job in detail['tasks']:
                if job['ecg_id']==g['ecg_id']:
                    a.broken_barh([(job['start']/1000,job['service']/1000)],(y-.4,.8),facecolor=C[job['task']%7],edgecolor='white')
                    a.text((job['start']+job['end'])/2000,y,str(job['task']),color='white',ha='center',va='center',fontsize=8)
            labels.append(pl+' / '+str(g['ecg_id']));y+=1
    a.set_yticks(range(y),labels,fontsize=8);a.invert_yaxis();a.set_xlabel('Global time (us)   |   labels indicate task ID')
    end(f,'10_timeline')
    f,ax=fig('11   P32   /   layout and communication trade-off',2)
    for i,l in enumerate('AB'):
        rr=[one[('A_' if i==0 else '')+'P32_'+pl] for pl in BASIC]
        for a,k,div,txt in zip(ax,['elapsed_time_ns','logical_intermediate_bytes'],[1000,1024],['Latency (us)','Remote intermediate data (KiB)']):
            a.bar(np.arange(4)+.36*(i-.5),[float(v[k])/div for v in rr],width=.35,label=l,color=C[i]);a.set_xticks(range(4),BASIC);a.set_ylabel(txt);a.legend()
    end(f,'11_layout')
    f,ax=fig('12   Resource frontier   /   bubble area reflects resident capacity',2)
    for a,k in zip(ax,['L32','P32']):
        for v in read(E,'joint_designs'):
            if v['profile']!=k:continue
            u=int(v['single_storage_B'])/1024;y=float(v['throughput'])
            a.scatter(u,y,s=25*int(v['residents_8banks']),c=C[1] if v['pareto']=='True' else '#aaa')
            a.annotate(v['placement'],(u,y),xytext=(0,12),textcoords='offset points',ha='center')
        a.margins(.2,.35);a.set_title(k);a.set_xlabel('Single ECG storage (KiB)');a.set_ylabel('Eight-bank throughput (experts/s)');a.ticklabel_format(useOffset=False)
    end(f,'12_pareto')
if __name__=='__main__':charts(Path(sys.argv[1]),Path(sys.argv[2]))
