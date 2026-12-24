"""All plot coordinates come from the run directory."""
from .v3_common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import takewhile
import sys
NAVY,TEAL,GOLD,BLUE,RED='#223a5b','#008675','#d89021','#4788bf','#bd5050'
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.titleweight':'bold','axes.labelcolor':NAVY,'text.color':NAVY,
                     'axes.edgecolor':'#bbc7d2','axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
def draw(D):
    P=D/'figures';P.mkdir(exist_ok=True)
    def read(file):
        with open(D/(file+'.csv')) as f:return list(csv.DictReader(f))
    def vals(rows,key):return np.array([float(r[key]) for r in rows])
    def fig(title,n=1):
        f,a=plt.subplots(1,n,figsize=(10,4.6),layout='constrained')
        f.suptitle(title,fontsize=15,fontweight='bold',color=NAVY)
        return f,a
    def finish(f,name):
        f.savefig(P/(name+'.png'),dpi=160,facecolor='white')
        plt.close(f)
    def bars(a,x,y,label,color=TEAL,fmt='%.2f'):
        b=a.bar(x,y,color=color,width=.65)
        a.bar_label(b,fmt=fmt,padding=3,fontsize=9)
        a.set_ylim(0,max(y)*1.18 or 1)
        a.set_ylabel(label)
    m=read('dram_microbenchmarks')
    f,ax=fig('01   Effective weight processing rate by access pattern',2)
    for a,rows,title in zip(ax,[m[:4],m[10:13]],['Native MACPB  |  two pCH','Single-bank RD proxy  |  256 reads per bank']):
        bars(a,[r['case'].replace('M4_RD','Banks ').replace('_','\n') for r in rows],vals(rows,'effective_weight_rate'),'Group GB/s',BLUE if a==ax[0] else TEAL)
        a.set_title(title,fontsize=10)
    finish(f,'01_patterns')
    f,ax=fig('02   Native MACPB row behavior and command counts',2)
    x=['Hit','Sequential','Free','Barrier']
    bottom=np.zeros(4)
    for key,color in zip(['hit','miss','conflict'],[TEAL,GOLD,RED]):
        y=vals(m[:4],'row_'+key+'_count')/vals(m[:4],'pim_command_count')*100
        ax[0].bar(x,y,bottom=bottom,label=key,color=color);bottom+=y
    ax[0].set_ylabel('Share of requests (%)');ax[0].legend(ncol=3,loc='upper center');ax[0].set_ylim(0,120)
    for j,op in enumerate(['act','pre']):
        b=ax[1].bar(np.arange(4)+.36*(j-.5),vals(m[:4],op+'_count'),width=.35,label=op.upper(),color=[NAVY,BLUE][j])
        ax[1].bar_label(b)
    ax[1].set_xticks(range(4),x);ax[1].legend();ax[1].set_ylabel('Commands');ax[1].set_ylim(0,38)
    finish(f,'02_rows')
    f,ax=fig('03   Physical mapping at fixed V2-F resources',2)
    w=read('weight_mapping_results')
    for j,(label,col) in enumerate([('A',NAVY),('B',TEAL)]):
        rows=w[j*3:j*3+3]
        for a,key,unit in zip(ax,['allocated_weight_bytes','elapsed_time_ns'],[2**20,1e3]):
            a.plot(range(3),vals(rows,key)/unit,'o-',color=col,label='Layout '+label)
            a.set_xticks(range(3),['Matrix','Tile','Row-aligned'])
    for a,label in zip(ax,['Allocation (MiB)','Latency (us, zoomed)']):
        a.set_ylabel(label);a.legend()
    finish(f,'03_mapping')
    tr=D/'traces'/'default'
    def first(name,k,limit):
        with open(tr/(name+'_trace.csv')) as h:return list(takewhile(lambda r:int(r[k])<limit,csv.DictReader(h)))
    commands=first('dram_command','global_time_ps',145000)
    beats=first('mac_beat','pu_cycle',145)
    returns=first('weight_completion','fifo_pu_cycle',145)
    f,a=fig('04   First Gate dot   /   native DRAM commands to PU consumption')
    for j in range(4):
        y=3*(3-j)
        for offset,items,key,scale,col,label in [(2,commands,'global_time_ps',.001,NAVY,'ACT / RD issue'),(1,returns,'fifo_pu_cycle',1,GOLD,'FIFO ready'),(0,beats,'pu_cycle',1,TEAL,'MAC active')]:
            ranges=[(float(v[key])*scale,.769 if offset==2 else 1) for v in items if int(v['bank_id'])==j]
            a.broken_barh(ranges,(y-.36+offset,.72),facecolors=col,label=label if j==0 else None)
    a.set_yticks([10,7,4,1],[f'Bank {j}' for j in range(4)])
    a.set_xlabel('Global time (ns)');a.legend(ncol=3,loc='upper left');a.set_ylim(-1,13.5)
    finish(f,'04_pipeline')
    h=[r for r in first('fifo','pu_cycle',180) if r['bank_id']=='0']
    f,a=fig('05   Bank 0   /   FIFO before consumption and weight stalls')
    t=vals(h,'pu_cycle')
    for k,c in [('allocated_bytes',NAVY),('reserved_bytes',BLUE),('available_bytes',TEAL)]:
        a.step(t,vals(h,k),where='post',label=k.split('_')[0],color=c,lw=1.7)
    a.fill_between(t,-16,-4,where=vals(h,'stall')>0,step='post',color=RED,alpha=.8,label='no ready weight')
    a.set_ylabel('FIFO (B)');a.set_yticks(range(0,129,32));a.set_xlabel('PU cycle');a.set_ylim(-20,165);a.legend(ncol=4)
    finish(f,'05_fifo')
    L=read('mac_lane_sensitivity')
    f,ax=fig('06   Lane scaling under a shared DRAM issue limit',2)
    for i,col in enumerate([BLUE,TEAL]):
        rows=L[i*5:i*5+5]
        for a,key,mult in zip(ax,['effective_weight_rate','mac_arithmetic_utilization'],[1,100]):
            a.plot([r['lanes'] for r in rows],vals(rows,key)*mult,'o-',color=col,label=rows[0]['slots']+' slots')
            a.set_xlabel('MAC lanes per bank');a.legend()
    ax[0].set_ylabel('Group GB/s (zoomed)');ax[1].set_ylabel('Arithmetic utilization (%)')
    finish(f,'06_lanes')
    f,ax=fig('07   Input sharing with DRAM-induced bank skew',2)
    I=read('input_sharing_results')
    for a,key,scale,label in zip(ax,['elapsed_time_ns','input_network_payload_bytes'],[1e3,2**20],['Latency (us)','Shared network payload (MiB)']):
        bars(a,['Private','Free','Dot sync','Chunk'],vals(I,key)/scale,label,[NAVY,TEAL,GOLD,BLUE],fmt='%.3f' if scale>1000 else '%.1f')
    finish(f,'07_input')
    f,ax=fig('08   Matched Z port bandwidth   /   one port vs. four slices',2)
    z=read('zbuffer_results')[:6]
    for a,key,scale,label in zip(ax,['elapsed_time_ns','z_port_active_bank_cycles'],[1e3,1e3],['Latency (us)','Port activity (thousand bank-cycles)']):
        for j,col in enumerate([NAVY,TEAL]):
            b=a.bar(np.arange(3)+(j-.5)*.36,vals(z[j::2],key)/scale,width=.35,label=['Z1','Z3'][j],color=col)
            a.bar_label(b,fmt='%.1f',fontsize=8)
        a.set_xticks(range(3),['64 / 128','16 / 32','8 / 16']);a.set_xlabel('Lanes / aggregate B per PU cycle')
        a.set_ylim(0,a.get_ylim()[1]*1.2);a.set_ylabel(label);a.legend(ncol=2)
    finish(f,'08_zports')
    f,ax=fig('09   Layout trade-off with identical endpoints',2)
    C=read('layout_comparison')[4:]
    for j,col in enumerate([NAVY,TEAL]):
        for a,key,scale in zip(ax,['elapsed_time_ns','physical_bus_payload_bytes'],[1e3,1024]):
            a.bar(np.arange(5)+(j-.5)*.38,vals(C[j::2],key)/scale,width=.37,label='Layout '+C[j]['layout'],color=col)
            a.set_xticks(range(5),['B'+str(i) for i in range(2,7)])
            a.set_ylim(0,1900 if scale==1000 else 40);a.legend(ncol=2)
    ax[0].set_ylabel('Latency (us)');ax[1].set_ylabel('BG payload incl. output (KiB)')
    finish(f,'09_layout')
    F=read('v1_v2_v3_comparison')
    names=['V1\nIdeal','V2-F\nIdeal','V1\nDRAM','V2-F\nDRAM','V3\nBalanced','V3\nPerformance','V3\nStorage']
    f,a=fig('10   Single-expert latency   /   Layout B')
    bars(a,names,vals(F,'elapsed_time_ns')/1000,'Latency (us)',[BLUE,BLUE,NAVY,NAVY,TEAL,TEAL,GOLD],'%.3f')
    finish(f,'10_latency')
    f,a=fig('11   Four-bank storage budget   /   Layout B')
    bottom=np.zeros(7)
    for k,col in zip(['private_input_storage','shared_input_storage','activation_storage','z_storage','output_storage','weight_fifo_storage','explicit_register'],[NAVY,BLUE,RED,TEAL,GOLD,'#9f70a8','#aaaeb6']):
        h=vals(F,k+'_bytes')/1024
        a.bar(names,h,bottom=bottom,label=k.replace('_storage','').replace('_',' '),color=col)
        bottom+=h
    a.set_ylabel('KiB per group');a.legend(ncol=2)
    finish(f,'11_resources')
    f,a=fig('12   Measured candidates   /   projection of the resource vector')
    cloud=[r for r in read('dram_expert_results') if r['case'].startswith(('L','F','joint','D'))]
    front=read('pareto_candidates')
    for rows,label,col,size in [(cloud,'Screened', '#ced6df',35),(front,'Non-dominated',NAVY,26)]:
        a.scatter(vals(rows,'total_storage_bytes')/1024,1e6/vals(rows,'elapsed_time_ns'),label=label,color=col,s=size)
    for i,(dx,dy) in enumerate([(30,-24),(30,10),(30,16)]):
        row=F[4+i];x=float(row['total_storage_bytes'])/1024;y=1e6/float(row['elapsed_time_ns'])
        a.scatter(x,y,marker='D',s=45,color=[BLUE,TEAL,GOLD][i])
        a.annotate(names[4+i].splitlines()[1],(x,y),xytext=(dx,dy),textcoords='offset points',arrowprops={'arrowstyle':'-','color':NAVY})
    a.set_xlabel('Extended storage (KiB per group)');a.set_ylabel('Reciprocal latency (1/ms)');a.legend(loc='center right')
    a.margins(y=.15)
    finish(f,'12_pareto')
if __name__=='__main__':draw(Path(sys.argv[1]))
