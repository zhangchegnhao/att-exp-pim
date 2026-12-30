from base import *
a0=load(p/'physical_resource_hierarchy.json')
assert len(banks)==1024==len(a0['bank_resources'])
assert all({k:str(v) for k,v in x.items()}==y for x,y in zip(a0['bank_resources'],banks))
assert len(set(r['bank_uid'] for r in banks))==1024
assert Counter(r['die_id'] for r in banks)==dict.fromkeys(map(str,range(8)),128)
assert load(p/'heterogeneous_stack_topology.yaml')==prior['topology']
assert load(p/'hbm3_reference_topology.yaml')['levels']==[16,2,2,4,4,16384,32]
assert att['resources']['hw_storage_B']==474016
inputs=[u/'SYS-EXP-00_precheck_report.md',p.parents[1]/'SYS-EXP-00B-0/run01/SYS-EXP-00B-0_report.md']+[p/name for name in '''SYS-EXP-00B-1A_report.md heterogeneous_stack_topology.yaml physical_resource_hierarchy.json
channel_die_mapping.csv topology_parameter_sources.csv unified_backend_config.yaml resource_sharing_matrix.csv
internal_pim_port_spec.md pim_command_extension.md write_completion_semantics.md att_unified_supply_results.csv
exp_unified_supply_results.csv integration_readiness_updated.json missing_parameters_updated.csv'''.split()]
inputs+=[bundle/'final_att_dram.yaml',bundle/'att_dram_resource_ledger.csv',s/'hbm_domain/domain.hpp',Path('configs/qwen3_30b_a3b.yaml'),Path('docs/expert_die_phase_b.md'),Path('ramulator_bridge/ecg_stream.h'),Path('configs/expert_die_v4_phase_b.yaml'),Path(load(u/'baseline.yaml')['expert_candidates'])]
out('input_checksums.csv',[dict(source=str(x),sha256=sha(x),size=x.stat().st_size) for x in inputs])
ref=dict(dram_dies_per_stack=8,base_logic=1,channels_per_stack=16,pseudo_channels_per_channel=2,ranks_per_pseudo_channel=2,
    bank_groups_per_slice=4,banks_per_bank_group=4,banks_per_slice=16,logical_slices_per_stack=64,logical_banks_per_stack=1024,
    logical_slices_per_die=8,logical_banks_per_die=128,logical_address_span_per_stack_gib=16,raw_reference_B=raw,rows=16384,columns=32,
    row_B=row,org='HBM3_8Gb_2R',timing=prior['timing'],external_pin_peak_GBs=5.2*1024/8,physical_node=None,physical_mm2=None,
    classification='ARCHITECTURAL_ASSUMPTION',base_logic_included_in_die_area=False)
save('hbm3_reference_die.yaml',ref)
common=dict(slices=8,banks=128,BGs=32,raw_B=raw,scope='one candidate die',status='ARCHITECTURAL_ASSUMPTION')
save('normal_dram_resource_model.json',dict(**common,PU=0,controllers='8 shared channel controllers',external_dq='8 shared pCH groups',dies=[0,1,2,3]))
A=[]
for r in csvin(bundle/'att_dram_resource_ledger.csv'):
    n=int(r['copies'])*int(r['quantity'])
    A.append(dict(**r,per_slice=n,per_die=n*8,die_storage_B=8*int(r['storage_B']),limit='S0 16 B/beat per slice, one stream; see width_bits and ports_total',rule='8 x original '+r['level']+' groups per slice inventory'))
assert sum(r['die_storage_B'] for r in A)==474016*8
out('att_die_resource_breakdown.csv',A)
ac={r['component']:r['per_die'] for r in A}
assert ac['FP16 multiplier']==2048 and ac['EXP']==64 and ac['SRNU FMA']==32
save('att_die_resource_model.json',dict(**common,PU=128,S0=8,softmax=32,SRNU=8,buffer_B=474016*8,components=ac,frequency_MHz=500,layout='Extended-M6 D T1/T2/T4/T8 R0',dies=[4,5]))
save('att_resource_replication_rules.json',dict(bank=128,bg=32,pch_slice=8,S0='one per slice',R0='one per slice',softmax='one per BG',controller='shared per channel',limit='no linear throughput inference',ledger='att_die_resource_breakdown.csv'))
E=[]
def unit(name,scope,q=1,size=0,limit='',area='control'):
    groups={'worker':128,'ECG':32,'slice':8}[scope]
    E.append(dict(component=name,scope=scope,per_group=q,groups=groups,per_slice=groups*q//8,per_die=groups*q,each_B=size,die_storage_B=groups*q*size,limit=limit,area=area))
q=prior['exp_params']
assert (q['lanes'],q['fifo'],q['active'],q['rate'],q['placement'],q['layout'])==(32,256,4,32,'G4','B')
unit('PU','worker',limit='one shared Gate Up Down path')
unit('FP16 MAC lane','worker',32,limit='FP32 accumulation, active count <= 32',area='compute')
unit('FP32 accumulation','worker',limit='functional FP32 reduction, physical count unknown; roll into MAC proxy',area='included')
unit('SiLU','worker',limit='II 64, latency 64',area='compute')
unit('MUL','worker',limit='II 64, latency 4',area='compute')
unit('local port','worker',limit='32 B per tick, four per BG max',area='interconnect')
for name,n,b in [('input',1,4096),('weight FIFO',8,32),('activation',1,8),('output slots',2,64),('Z',1,1536)]:
    unit(name,'worker',n,b,'private; Z read <=64 B/tick','buffer')
unit('ECG queue','ECG',limit='one active task per ECG; physical wait depth unknown')
unit('broadcast and gather','ECG',limit='BG half duplex 16 B/tick',area='interconnect')
unit('inter BG','slice',limit='16 B/tick',area='interconnect')
unit('endpoint','slice',1,8448,'shared input fanout and collection','buffer')
eb=sum(r['die_storage_B'] for r in E)
assert eb==(71808+24576+8448)*8
out('exp_die_resource_breakdown.csv',E)
save('exp_die_resource_model.json',dict(**common,PU=128,ECG=32,workers=128,lanes=4096,buffer_B=eb,frequency_MHz=1000,dies=[6,7],candidate='Balanced G4 B L32 E3',params=q))
save('exp_resource_replication_rules.json',dict(worker='one per Bank',ECG='four contiguous Workers within BG',E3='fixed placement retained, no new classification',slice='four independent ECG queues, shared endpoint and inter-BG bus',die='8 slices, no independent throughput assumption',G4_shard_B=2359296))
maps=[]
for idx in range(0,1024,4):
    r=banks[idx]
    if r['die_type']!='EXP_DRAM':continue
    maps.append(dict(die=r['die_id'],slice=idx//16,channel=r['channel_id'],pc=r['pseudo_channel_id'],rank=r['rank_id'],ecg=r['bank_uid'].rsplit('.',1)[0],workers=' '.join(x['bank_uid'] for x in banks[idx:idx+4]),matrix_per_bank_B=786432,slot_B=2359296,queue='one active per ECG'))
assert len({x['ecg'] for x in maps})==64
out('ecg_physical_mapping.csv',maps)
# Common analytical cell-equivalent model. No die mm² conversion.
# NAND2 FA=9, a mux with shared polarity=3. One partial-product AND costs two NANDs.
def mul(n,e):return 2*n*n+9*n*(n-1)+9*e+3*2*n
add=9*(27+8)+2*5*27*3
m16=mul(11,5);m32=mul(24,8)
mac=m16+add
fma=m32+add
# one polynomial multiply-add stage equivalent for each special function as a floor fixture
costs={'ATT':{'arithmetic':{'FP16 multiplier':2048*m16,'FP32 tree':1920*add,'FP32 accumulator':128*add,'local FMA':256*fma,
    'SRNU FMA reciprocal norm':32*fma+8*fma+32*m32,'Softmax MAX SUM SUB convert':128*(32*9+2*add+24*3),'EXP':64*fma},
    'control':{'issue and descriptor selectors':128*(32*3+32*9)+8*6*16*3+32*128*3},
    'interconnect':{'S0 16 to 1 + R0 and BG paths':8*(15*128+att['resources']['network_bits'])*3}},
    'EXP':{'arithmetic':{'shared MAC with FP32 sum':4096*mac,'SiLU and MUL':128*(fma+m16)},
    'control':{'Gate Up Down and FIFO select':128*(2*32*3+8*32*3+32*9),'ECG control':32*4*32*3},
    'interconnect':{'broadcast and gather':32*3*128*3+8*3*128*3,'local port':128*256*3}}}
buffer={'ATT':{r['component']:r['die_storage_B'] for r in A if r['die_storage_B']},'EXP':{r['component']:r['die_storage_B'] for r in E if r['die_storage_B']}}
assert sum(buffer['ATT'].values())==3792128
scenarios={};loss=[];ranges=[];areas=defaultdict(list);param=[];budgets={}
for name,gate,sram,eff,ctrl in zip(sc,[75,55,40],[25,20,16],[.50,.55,.70],
    [timing(0,6,2,11,0,4,1,8),timing(0,4,0,3,0,0,2,16),timing(1,0,0,0,1,0,4,16)]):
    scenario=dict(status='SENSITIVITY_ONLY',gate_cell_ratio=gate,sram_cell_ratio=sram,array_fraction=eff,logic_occupancy=.5,sram_occupancy=.63,reusable=0,controller=ctrl)
    scenarios[name]=scenario
    param.append(dict(scenario=name,**{k:v for k,v in scenario.items() if k!='controller'},base_die=1,unit='fixed die',density_B_per_die_area=raw/eff,die_mm2='N/A'))
    budgets[name]={}
    for die in atypes:
        total=0
        def entry(category,component,count,unit,area):
            areas[die].append(dict(scenario=name,category=category,component=component,count=count,unit=unit,added_fraction=area,mm2='N/A',status='SENSITIVITY_ONLY'))
        for cat,items in costs.get(die,{}).items():
            for k,v in items.items():
                x=v*gate/.50*eff/(8*raw);total+=x;entry(cat,k,v,'NAND2 equivalent',x)
        for k,v in buffer.get(die,{}).items():
            x=v*sram/.63*eff/raw;total+=x;entry('buffer',k,v,'byte',x)
        if die=='Normal':
            entry('cell array','data',raw,'B',0)
            entry('periphery','sense amps, row/column decoder, bank/BG control, TSV, wires, redundancy and spare (joint)',1,'shared pool',0)
            for r in areas[die][-2:]:r['fraction']=eff if r['category']=='cell array' else 1-eff
        # uniform full row displacement; one additional page per bank reserved for runtime / directory
        displaced=total
        unrounded=raw*displaced/eff
        remaining=16384-math.ceil(unrounded/(128*row))
        assert 0<remaining<=16384
        effective=remaining*row
        usable=effective//page*page-page
        assert usable>0
        result=dict(scenario=name,die=die,raw_B=raw,added_fraction=total,reused_fraction=0,displaced_fraction=displaced,
            continuous_loss_B=unrounded,loss_B=raw-effective*128,loss_ratio=1-effective/bank,rows_per_bank=remaining,effective_B=effective*128,
            alignment_B=128*(effective%page),runtime_reserve_B=page*128,usable_per_bank_B=usable,usable_B=usable*128,physical_validated=False)
        budgets[name][die]=result;loss.append(result)
        for b,r in enumerate(banks):
            if r['die_type'].split('_')[0].title().upper()!=die.upper():continue
            ranges.append(dict(scenario=name,die=r['die_id'],kind=die,bank=r['bank_uid'],start=b*bank,stop_exclusive=b*bank+usable,physical_stop_exclusive=b*bank+effective,logical_stop_exclusive=(b+1)*bank))
assert len(ranges)==3072
out('usable_address_ranges.csv',ranges)
for d in atypes:out(d.lower()+'_die_area_breakdown.csv',areas[d])
out('area_model_parameters.csv',param)
out('capacity_loss_breakdown.csv',loss)
save('die_capacity_model.json',budgets)
save('hardware_scenarios.yaml',scenarios)
cap={name:[budgets[name][d]['usable_per_bank_B'] for d in atypes] for name in sc}
save('effective_capacity_config.yaml',dict(order=atypes,limit_B=cap,granularity_B=row,allocation_B=page))
save('bandwidth_limited_backend.yaml',{name:v['controller'] for name,v in scenarios.items()})
save('heterogeneous_hardware_baseline.yaml',dict(status='ARCHITECTURAL_ASSUMPTION',frozen=False,architecture='B',topology=prior['topology'],timing=prior['timing'],
    scenario_required=True,order=atypes,scenarios={name:dict(bank_limits_B=cap[name],**scenarios[name]['controller']) for name in sc},GPU='MOCK_GPU',link='MOCK_LINK',stacks=None,model=model,die_models=[d.lower()+'_dram_resource_model.json' if d=='Normal' else d.lower()+'_die_resource_model.json' for d in atypes]))

