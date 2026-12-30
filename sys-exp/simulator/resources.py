"""Provenance and necessary storage bounds. No rank-to-die extrapolation."""
from io_utils import *
import shutil
from itertools import product
from math import ceil
from experiments.run_phase_b import params, topology, Residency, routes, statistics, assign, capacity

base=config(S/'configs/baseline.yaml')
hbm=config(S/'configs/heterogeneous_hbm.yaml')
att=config(base['attention'])
model=config(M)['model']
balanced=next(r for r in rows(base['expert_candidates']) if r['role']==base['diagnostic_fixture'])
shape=read(P/'cases/multi_L32_G4.json')['params']
expert_bytes=6*model['hidden_size']*model['moe_intermediate_size']
def matrix():
    for i,c in enumerate(base['B'],1):
        yield f'B{i:02}',c
    f=base['F']
    for i,(b,n) in enumerate(product(f['batch_sizes'],f['input_lengths']),1):
        yield f'F{i:02}',[model['num_hidden_layers'],b,n,f['output_length']]

def inventory():
    items=[]
    def add(dev,key,value,unit,path,state='VERIFIED',uncertain='physical applicability'):
        items.append(dict(device=dev,parameter=key,value=value,unit=unit,source=str(path),
                          status=state,uncertainty=uncertain))
    for k,v in read(O/'hardware_freeze_manifest.json')['key_hashes'].items():
        add('source','digest',v,'SHA256',k,'VERIFIED','none')
    add('source','HEAD',(O/'before/head').read_text().strip(),'git commit','before/head','VERIFIED','check before/status')
    for section,keys,unit in [('pu','lanes acc_banks buffers dots','count'),('pu','frequency_mhz','MHz'),
            ('pu','latency feedback access','PU cycles'),('hardware','banks max_heads stream_limit srnu slots pcontexts','count'),
            ('hardware','query_Bpc control_Bpc link','B/PU cycle'),('hardware','controller_budget_B extent_B schedule_B capacity','B'),
            ('memory','tCK_ps pu_ps','ps'),('memory','burst row allocation reserve bank_size transpose','B'),
            ('memory','queue outstanding','entries'),('memory','setup','model cycles'),
            ('hardware','layout arch supply design','mode'),('precision','kv query state output','format'),
            ('policy','default scope','policy'),('capacity','simulated_B_per_bank simulated_B_per_PCH','B')]:
        for key in keys.split():
            add('ATT',section+'.'+key,att[section][key],unit,base['attention'])
    for k,v in att['memory'].items():
        if k.startswith('n'): add('ATT',k,v,'DRAM tCK',base['attention'])
    for k,v in att['resources'].items():
        if k.startswith('area'): add('ATT',k,v,'D proxy',base['attention'],'ASSUMPTION','uncalibrated')
    for r in rows(A/'att_dram_resource_ledger.csv'):
        add('ATT',r['component']+' @'+r['level'],r['quantity'],r['unit']+' x '+r['copies'],A/'att_dram_resource_ledger.csv')
    for key in ('hw_storage_B','query_rf','weight_rf','outputs','accum','vtb','fifo_B','pcontext_B'):
        add('ATT',key,att['resources'][key],'B',base['attention'])
    for k,u in dict(lanes='lanes/Bank',fifo='B',rate='B/cycle/Bank',gran='B',intra='B/cycle',inter='B/cycle',z='B/cycle',
                    layout='mode',placement='mode',ii='cycles',active='count',aggregate='B/cycle').items():
        add('EXP',k,shape[k],u,P/'cases/multi_L32_G4.json','VERIFIED','Balanced only')
    for k,v,u in [('PU',16,'per logical slice'),('clock',1,'GHz'),('dram',769,'ps'),('weight',expert_bytes,'B/expert'),
                  ('out slots',2,'64 B slots'),('input',4096,'B/token'),('output',8192,'B/token'),
                  ('activation',8,'B'),('format','FP16 / FP32','input / accumulator'),('ECG','G4 E3','Balanced'),
                  ('kernel','Gate/Up/SiLU/MUL/Down','local')]:
        add('EXP',k,v,u,'docs/expert_die_phase_b.md §2,10','VERIFIED')
    for k,v in [('channel',16),('pCH/channel',2),('rank/pCH',2),('BG/rank',4),('banks/BG',4),('rows/bank',16384),('columns',32)]:
        add('IDRAM',k,v,'count','docs/attacc_dram_analysis.md §组织和地址','VERIFIED','die assignment unknown')
    for k,v in hbm.items():
        if 'dies' in k: add('HBM',k,v,'dies','heterogeneous_hbm.yaml','ASSUMPTION','candidate')
    for dev,key,unit,src in [('HBM','stack count','stacks','heterogeneous_hbm.yaml'),('HBM','TSV and external BW','B/ns','heterogeneous_hbm.yaml'),
        ('HBM','setup / sync','ns','heterogeneous_hbm.yaml'),('EXP','area + control','mm²','docs/expert_die_phase_b.md §12'),
        ('GPU','operators','ns','third_party/attacc_simulator/src/devices.py:134-192'),
        ('system','energy','J',A/'att_dram_energy_profile.csv'),('GPU','EXP weight access','path','docs/expert_die_phase_b.md §12')]:
        add(dev,key,'UNKNOWN',unit,src,'BLOCKED','no applicable calibration or interface')
    for dev in ('Normal','ATT','EXP'):
        for key in ('raw','effective','reserved','area_loss'):
            add(dev,key,'UNKNOWN','B/die','heterogeneous_hbm.yaml','BLOCKED','no physical density / layout')
    extra_inventory(add)
    table('hardware_parameter_inventory.csv',items)

def extra_inventory(add):
    for k,v,u in [('rank_slice_bytes',16*16384*1024,'B'),('logical_address_space',16*2*2*16*16384*1024,'B'),
                  ('slice_lanes_ATT',16*att['pu']['lanes'],'lanes'),('slice_lanes_EXP',16*shape['lanes'],'lanes')]:
        add('logical',k,v,u,'docs/attacc_dram_analysis.md + ATT/EXP configs','DERIVED','address space only')
    for k,v,u in [('channel_to_die','MISSING','map'),('shared_command_data_buses','MISSING','binding'),
                  ('PU_to_physical_Bank','MISSING','binding'),('TSV_sharing','MISSING','map')]:
        add('HBM',k,v,u,'docs/simulator_analysis.md','BLOCKED','no physical ownership')
    for k,v,u in [('H100 off chip preset',3352,'GB/s'),('PIM preset per HBM',16,'GiB')]:
        add('AttAcc',k,v,u,'third_party/attacc_simulator/src/config.py','ASSUMPTION','not adopted')
    add('ATT','local supply S0',16,'B/PU cycle/path','att_dram/mapping/supply.py','VERIFIED','simulation only')
    add('EXP','P32 active streams',2,'per BG',P/'cases/multi_P32_G8.json','VERIFIED','simulation only')
    add('EXP','power','UNKNOWN','W','docs/expert_die_phase_b.md §12','MISSING','no power model')
    add('ATT','physical area','UNKNOWN','mm²',A/'limitations.md','MISSING','D proxy only')

def resources():
    for name in ['heterogeneous_hbm.yaml','baseline.yaml']:
        shutil.copyfile(S/'configs'/name,O/name)
    inventory()
    assert sum(hbm[x+'_dram_dies'] for x in ['normal','attention','expert'])==hbm['dies_per_stack']==8
    assert hbm['rank_to_die'] is None and base['hot_cold_partition'] is None
    sharing=[('GPU','operator/cache','GPU local','cache calibration missing'),('Normal','weights/runtime','placement intent','no rank map'),
      ('ATT','Bank PU / RF / VTB','bank local','ATT-06'),('ATT','Softmax / Gamma','4 Banks per BG','ATT-06'),
      ('ATT','R0 / Query / descriptors','16 Banks per PCH slice','ATT-06'),
      ('EXP','PU / FIFO','bank local','V4'),('EXP','ECG FIFO','resident experts in ECG','V4'),
      ('EXP','fabric / commands','BG, inter-BG / channel','V4'),
      ('GPU+ATT+EXP+Normal','Base logic / TSV / controller / external / commands','UNKNOWN, shared hazards','no independent allocations'),
      ('same or mixed dies','channel / pCH / BG binding','UNKNOWN','cannot partition by ratio')]
    table('resource_sharing_matrix.csv',[dict(owner=a,resource=b,sharing=c,evidence=d) for a,b,c,d in sharing])
    write('system_resource_map.json',dict(system=dict(GPU='unprofiled',HBM=hbm),logical_org=att['memory']['org'],
          local_slice='one channel/pCH/rank tuple, 4 BG x 4 Bank x 1 PU',sharing=sharing,att_buffers=att['resources'],
          exp_fixture=shape,physical_map=None,admission='BLOCKED'))
    write('capacity_model.json',dict(stack='4*Cnormal + 2*Catt + 2*Cexp',system='stack_count * stack',
        effective_bytes=hbm['effective_bytes_per_die'],att_model=att['capacity'],att_sensitivity=rows(A/'att_dram_capacity_profile.csv'),
        exp_sensitivity=rows(E/'capacity_results.csv'),scope='isolated logical slices only; no physical loss point selected'))

def weights():
    m=model
    h,d,v=m['hidden_size'],m['head_dim'],m['vocab_size']
    q,k=m['num_attention_heads']*d,m['num_key_value_heads']*d
    tensors=[]
    def put(l,n,size,where='Normal',eid='-',note='shape only'):
        tensors.append(dict(layer=l,tensor=n,expert=eid,logical_B=size*2,target=where,address='BLOCKED',scope=note))
    put(-1,'embedding',h*v)
    put(-1,'LM head',v*h,note='ASSUMPTION untied')
    put(-1,'final norm',h,note='ASSUMPTION RMS scale')
    for l in range(m['num_hidden_layers']):
        for name,size in [('Q',h*q),('K',h*k),('V',h*k),('O',q*h),('router',h*m['num_experts']),
                          ('input norm',h),('post norm',h),('Q norm',d),('K norm',d)]:
            put(l,name,size,note='ASSUMPTION RMS scale' if 'norm' in name else 'shape only')
        for e in range(m['num_experts']):
            for op in ['gate','up','down']:
                put(l,op,h*m['moe_intermediate_size'],'Normal|EXP',e,'unclassified')
    assert len({(x['layer'],x['expert'],x['tensor']) for x in tensors})==len(tensors)
    return tensors

def check_capacity():
    ts=weights()
    out=[]
    for name,(l,b,n,o) in matrix():
        non=sum(t['logical_B'] for t in ts if t['layer']<l and t['expert']=='-')
        exp=l*model['num_experts']*expert_bytes
        total=n+o-1
        kv=4*l*model['num_key_value_heads']*model['head_dim']*b*total
        pages=ceil(total/32)*b*l*model['num_key_value_heads']
        out.append(dict(id=name,layers=l,batch=b,prompt=n,outputs=o,peak_tokens_per_request=total,
            non_expert_B=non,expert_B=exp,hot_B='UNKNOWN',cold_B='UNKNOWN',KV_B=kv,
            page_padding_B=pages*16384-kv,extent_metadata_B=pages*att['hardware']['extent_B'],
            remaining_metadata_B='UNKNOWN',runtime_B='UNKNOWN',replication_B='UNKNOWN',normal_capacity_B='UNKNOWN',
            att_capacity_B='UNKNOWN',exp_capacity_B='UNKNOWN',loss_B='UNKNOWN',utilization='UNKNOWN',
            logical_B=non+exp+kv,admission='BLOCKED'))
    table('capacity_report.csv',out)
    table('model_weight_mapping.csv',ts)
    assert sum(x['logical_B'] for x in ts)==out[-1]['non_expert_B']+out[-1]['expert_B']
    print('System capacity BLOCKED. Unplaced logical bytes',out[-1]['logical_B'])

def fixture(count=1):
    p=params(4,'L32',count)
    f,c=statistics(routes('W2',4096,2,1042))
    ids=assign('E3',4,capacity(p,4)['experts_per_ecg'],f,c)
    assert ids==json.loads(balanced['mapping'])
    return p,Residency(p,topology(16,4),[((0,i),j) for i,j in enumerate(ids)])

def placement():
    p,t=fixture()
    gold={int(v['expert_id']):v for v in rows(E/'expert_placement_table.csv') if v['case']==balanced['case']}
    assert len(gold)==len(t.rows)==16
    mem=[]
    for (_,eid),r in t.rows.items():
        assert all(str(v)==gold[eid][key] for key,v in r.items())
        for op in ['gate','up','down']:
            for b,a in zip(r['physical_bank_ids'],r[op+'_weight_addresses']):
                end=a+expert_bytes//12
                assert a%1024==0 and b<<24<=a<end<=(b<<24)+capacity(p,4)['available_per_bank']
                mem.append(dict(space='Balanced.EXP.Ch0.pCh0.Ra0',bank=b,object=f'{eid}.{op}',start_B=a,end_B=end))
    spans=sorted((x['start_B'],x['end_B']) for x in mem)
    assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
    assert sum(b-a for a,b in spans)==16*expert_bytes
    table('expert_placement.csv',[dict(scope='Balanced synthetic residents only',**x) for x in t.rows.values()])
    table('memory_mapping.csv',mem)
    print('Historical E3 placement exactly matched. No full-model allocation.')

if __name__=='__main__':
    resources()
    check_capacity()
    placement()
