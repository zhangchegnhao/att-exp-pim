import re, subprocess,sys
from collections import Counter,defaultdict
from .v3_common import *

def native(out,name,lines=None,npc=False,refresh=True):
    p=out/'native'/name
    p.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((R/'attacc_bank.yaml').read_text())
    tr=p/'input.trace'
    tr.write_text((R/'trace_gen/attacc_bank.trace').read_text() if lines is None else '\n'.join(lines)+'\n')
    cfg['Frontend']['path']=str(tr.resolve())
    m=cfg['MemorySystem']
    if npc: m['DRAM']['timing']['preset']+='_NPC'
    if not refresh: m['Controller']['RefreshManager']['impl']='No'
    m['Controller']['plugins'][0]['ControllerPlugin']['path']=str((p/'cmd').resolve())
    y=p/'run.yaml'
    y.write_text(yaml.safe_dump(cfg))
    with open(p/'stdout.log','w') as f:
        subprocess.run([R/'ramulator2','-f',y.resolve()],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=40)
    t=int(re.search(r'memory_system_cycles:\s*(\d+)',(p/'stdout.log').read_text())[1])
    return t,p/'cmd.ch0'
def read(path):
    return [(int(r[0]),r[1],*map(int,r[2:])) for r in csv.reader(path.open(),skipinitialspace=True)]
def characterize(D):
    t,p=native(D,'official')
    print('official',t,read(p)[:3])
    assert t==273
    lib,d=bridge()
    params=[]
    def add(k,v,u,note,line,src='src/dram/impl/HBM3-PIM.cpp'):
        params.append(dict(parameter=k,value=v,unit=u,source_file=src,source_location=line,configuration='attacc_bank.yaml HBM3_8Gb_2R 5.2Gbps',interpretation=note))
    for k,v in zip('channel pseudo_channel rank bank_group bank row column'.split(),[16,2,2,4,4,16384,32]):
        add(k,v,'count','per parent; rank is logical','12-22,228-265 + YAML org')
    for k in 'rate tCK_ps nCL nBL nRCDRD nRP nRAS nRC nRTPL nCCDS nCCDL nCCDAB nCCDSB nRRDS nRRDL nFAW nRFC nREFI'.split():
        add(k,lib.timing(d,k.encode()),{'tCK_ps':'ps','rate':'MT/s'}.get(k,'tCK'),'runtime IDRAM lookup','32-36,297-359')
    for k,v,u,s,l,msg in [('transaction',32,'B','src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp','29-36','prefetch x8, 32 bits'),('row_bytes',1024,'B','src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp','65-81','32 mapped columns'),('mac_elements',16,'FP16/bank','trace_gen/gen_trace_attacc_bank.py','23,394','trace convention, no lane datapath'),('PU_clock','UNKNOWN','ps','src/dram/impl/HBM3-PIM.cpp','149-155','no PU clock'),('power_W','UNKNOWN','W','src/dram/impl/HBM3-PIM.cpp','32-36','NPC changes nCCDAB/SB 6 to 4'),('refresh','AllBankHBM3','policy','src/dram_controller/impl/refresh/all_bank_refresh_hbm3.cpp','26-52','two pCH requests per channel per nREFI'),('local_raw_rate','UNKNOWN','GB/s','src/dram_controller/impl/hbm3_pim_controller.cpp','126-162','no separate PIM data return')]:
        add(k,v,u,msg,l,s)
    save(D/'dram_parameters.csv',params)
    clock=lib.timing(d,b'tCK_ps')
    assert clock==769
    scope={'PB':2,'SB':16,'AB':64,'RD':1}
    save(D/'pim_command_semantics.csv',[dict(request=req,command='MAC'+op if op!='RD' else 'RD',banks=scope[op],scope=s,bytes_per_bank=32,FP16_per_bank=16,ACT=act,PRE=pre,same_BG_gap=gap,completion=done,source='src/dram/impl/HBM3-PIM.cpp:365-500; src/dram/lambdas/action.h:29-101; src/dram_controller/impl/hbm3_pim_controller.cpp:126-162') for op,req,s,act,pre,gap,done in [('AB',4,'channel','ACTAB','PREA',6,'issue'),('SB',5,'same Ba across BG Ra pCH','ACTSB','PRESB',6,'issue'),('PB',6,'same Ra BG Ba across pCH','ACTPB','PREPB',4,'issue'),('RD',0,'one bank (V3 proxy)','ACT','PRE',4,'CL+BL')]])
    rows=[]
    def measure(name,op='PB',n=32,banks=1,serial=False,npc=False,refresh=True):
        a=[((j%banks)<<24)+((j%2)*1024+(j//2%32)*32 if name.startswith('M3') else j//banks*32) for j in range(n*banks)]
        local=op=='RD'
        if local:
            file=D/(name+'.cmd')
            lib.micro(d,n,banks,bytes(file))
            total=read(file)[-1][0]+21
        else:
            lines=[v for addr in a for v in ([f'PIM_MAC_{op} {addr:#x}']+(['PIM_BARRIER 0x0'] if serial else []))]
            total,file=native(D,name,lines,npc,refresh)
        data=read(file)
        cmds=Counter(r[1] for r in data)
        target='RD' if local else 'MAC'+op
        issued=[r for r in data if r[1]==target]
        actual=[(r[6]<<24)+r[7]*1024+r[8]*32 for r in issued]
        print(name,total,cmds,actual==a,flush=True)
        assert Counter(actual)==Counter(a) and (not serial or actual==a)
        act=sum(v for k,v in cmds.items() if k.startswith('ACT'))
        pre=sum(v for k,v in cmds.items() if k.startswith('PRE'))
        times=defaultdict(list)
        for r in issued:times[r[6]].append(r[0]+(21 if local else 0))
        ns=total*clock/1000
        useful=len(a)*32*scope[op]
        hits=len(a)-act
        # ACT following explicit row replacement versus cold/refresh opening.
        opened={}; conflicts=0
        for r in data:
            if r[1]=='REFab':opened.clear()
            if r[1].startswith('ACT'):
                conflicts+=int(r[6] in opened and opened[r[6]]!=r[7])
                opened[r[6]]=r[7]
        gap=np.diff([r[0] for r in issued])
        rows.append(dict(case=name,mode='B' if local else 'A',command=target,banks=banks*scope[op],banks_per_command=scope[op],dram_cycles=total,pu_cycles='NA',elapsed_time_ns=ns,useful_weight_bytes=useful,transferred_weight_bytes=useful,effective_weight_rate=useful/ns,per_bank_GBs=useful/ns/(banks*scope[op]),row_hit_count=hits,row_miss_count=act-conflicts,row_conflict_count=conflicts,act_count=act,pre_count=pre,pim_command_count=0 if local else len(a),command_issue_interval=float(np.mean(gap)),median_gap=float(np.median(gap)),reordered_positions=sum(x!=y for x,y in zip(a,actual)),refresh_commands=cmds['REFab'],refresh=refresh,npc=npc,request_queue_wait_cycles='UNKNOWN',refresh_stall_cycles='UNKNOWN' if cmds['REFab'] else 0,per_bank_completion_time=json.dumps({str(k):v[-1] for k,v in times.items()}),weight_arrival_interval=float(np.mean(np.diff(times[0]))) if local else 'UNKNOWN',endpoint='RD return' if local else 'native drain',rate_unit='GB/s'))
    measure('M1')
    measure('M2',n=256)
    measure('M3_free',n=32)
    measure('M3_barrier',n=32,serial=True)
    for op in ['PB','SB','AB']:
        measure('M4_'+op,op,banks=4 if op=='PB' else 1)
        measure('M4_'+op+'_NPC',op,banks=4 if op=='PB' else 1,npc=True)
    for b in [1,2,4]:
        measure(f'M4_RD{b}','RD',n=256,banks=b,refresh=False)
    for on in [False,True]:
        measure('M2_long_'+str(on),n=1536,refresh=on)
    assert {r["case"]:r["dram_cycles"] for r in rows if r["case"] in ("M1","M2","M3_free","M3_barrier")}==dict(M1=144,M2=1334,M3_free=186,M3_barrier=2004)
    save(D/"dram_microbenchmarks.csv",rows)
    save(D/'trace_calibration.csv',[dict(case='official',cycles=t,expected=273,status='PASS')]+[dict(case=r['case'],cycles=r['dram_cycles'],status='PASS') for r in rows])
if __name__=='__main__':characterize(Path(sys.argv[1]))
