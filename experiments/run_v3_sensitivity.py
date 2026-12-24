from multiprocessing import Pool
from .run_dram_expert import *
from shutil import copyfile

def run(D):
    assert json.loads((D/'cases/default.json').read_text())['returned']==294912
    assert 'PASS independent DRAM audit' in (D/'joint.log').read_text()
    assert 'OK' in (D/'integration.log').read_text()
    allrows=[]
    def batch(file,jobs,trace=()):
        with Pool(6,maxtasksperchild=3) as pool:
            rows=pool.map(execute,[(D,n,c,n in trace) for n,c in jobs],chunksize=1)
        save(D/(file+'.csv'),rows)
        allrows.extend(rows)
        return rows
    def make(name,**kw):return name,config(**kw)
    layouts=batch('weight_mapping_results',[make('W-'+l+str(o),layout=l,order=o) for l in 'AB' for o in range(3)])
    for r in layouts:
        assert r['allocated_weight_bytes']==json.loads((D/'address_validation.json').read_text())[r['case'][-2:]]['allocated_weight_bytes']
    fau=batch('fau_sensitivity',[make('D1_fast',fau=(12,4,1))]+[make(f'D1_{a}_{b}',fau=(64,a,b)) for a in [16,32,64] for b in [16,32,64]])
    inputs=batch('input_sharing_results',[make('D2_'+name,inp=(name[:2],name=='I2sync',128)) for name in ['I0','I2','I2sync','I3']])
    z=batch('zbuffer_results',[make(f'D3_{l}_{m}',lanes=l,z=(m,2*l)) for l in [64,16,8] for m in ['Z1','Z3']]+[make('D3_narrow',z=('Z1',8))])
    comm=batch('communication_results',[make(f'D4_{t}_{j}',out=(t,j)) for t in [16,32,64] for j in [1,2]]+
        [make(f'D5_{t}_{j}',gate=(t,j)) for t in [4,8,16] for j in [1,2,4]]+
        [make('D6_'+str(shared),partial=shared) for shared in [False,True]])
    assert comm[-1]['shared_io_blocked_cycles'] and z[-1]['z_operand_stall_cycles'] and any(r['output_stall_cycles'] for r in comm)
    cf=config();cf['memory']['zero_bus']=True
    batch('counterfactuals',[('CF_zero_link',cf),make('CF_no_refresh',refresh=False),make('CF_Z0',z=('Z0',128)),make('CF_ideal',backend='ideal')])
    batch('clock_sensitivity',[make('clock_'+str(p),pu_ps=p) for p in [500,769,1000,1538,2000]])
    print('PASS D1-D6')
    lanes=batch('mac_lane_sensitivity',[make(f'L{l}_F{f}',lanes=l,slots=f) for f in [2,4] for l in [8,16,32,64,128]])
    thresholds=[]
    for f in [2,4]:
        subset=[r for r in lanes if r['slots']==f]
        best=min(r['total_cycles'] for r in subset)
        for p in (90,95,99):
            x=min((r for r in subset if best*100>=p*r['total_cycles']),key=lambda r:r['lanes'])
            thresholds.append(dict(slots=f,percent=p,minimum_lanes=x['lanes'],best=best,limit=best*100/p,achieved=best/x['total_cycles']))
    save(D/'lane_thresholds.csv',thresholds)
    targets=sorted({8,16,*[x['minimum_lanes'] for x in thresholds]})
    fifo=batch('weight_fifo_sensitivity',[make(f'F{f}_O{o}_L{l}',slots=f,outstanding=o,lanes=l)
                      for l in targets for f in [1,2,4] for o in [1,2,4,8]],['F1_O1_L8'])
    invalid=[dict(case=f'F0_L{l}',lanes=l,slots=0,status='FAIL',reason='No unbuffered handshake') for l in targets]
    for r in invalid:
        try:backend('ramulator',slots=0)
        except ValueError:pass
        else:raise AssertionError()
    save(D/'weight_fifo_sensitivity.csv',fifo+invalid)
    dump(D/'invalid.json',invalid)
    batch('queue_sensitivity',[make(f'Q{q}',queue=q) for q in (1,2,4,8)])
    jobs=[]
    for l in targets:
        for j,(mode,t,g,o,count,f,depth) in enumerate([
                ('I0',4,1,16,2,4,4),('I0',8,4,32,2,4,4),('I2',4,1,16,2,4,4),
                ('I2',4,1,16,2,2,2),('I2',4,1,16,1,2,2),('I2',4,1,16,1,1,1),
                ('I2',4,1,16,2,1,1),('I2',8,4,32,2,2,2),('I2',4,4,16,2,2,2),
                ('I3',4,1,16,2,2,2),('I2',4,1,16,1,4,4),('I2',4,1,16,2,2,4)]):
            jobs.append(make(f'joint{l}_{j}',lanes=l,inp=(mode,False,l*2),z=('Z1',l*2),
                          gate=(t,g),out=(o,count),fau=(64,64,64),slots=f,outstanding=depth))
    joint=batch('joint_screen',jobs)
    # Resource vector minimization, with latency and throughput as separate dimensions.
    pool=joint+lanes+fifo+inputs+fau+z[:-1]+comm
    def vector(r):
        return (r['total_cycles'],r['lanes'],r['total_storage_bytes'],r['z_physical_ports'],r['z_buffer_read_bandwidth'],
                r['input_network_bw'],r['input_private_read_width'],r['outstanding'],r['queue'],1/r['silu_ii'],1/r['mul_ii'])
    def dominates(a,b):return a!=b and all(x<=y for x,y in zip(a,b))
    front=[]
    for r in pool:
        v=vector(r)
        if not any(dominates(vector(other),v) for other in pool) and all(vector(x)!=v for x in front):
            front.append(r)
    front.sort(key=lambda r:(r['total_cycles'],r['total_storage_bytes'],r['lanes']))
    save(D/'pareto_candidates.csv',front)
    perf=front[0]
    store=min(front,key=lambda r:(r['total_storage_bytes'],r['total_cycles']))
    bal=min((r for r in front if r['total_cycles']*99<=100*perf['total_cycles']),key=lambda r:(r['lanes'],r['total_storage_bytes'],r['total_cycles']))
    chosen={'balanced':bal,'performance':perf,'storage':store}
    for k,v in chosen.items():copyfile(D/'cases'/(v['case']+'.yaml'),D/(k+'.yaml'))
    dump(D/'selection.json',{k:v['case'] for k,v in chosen.items()})
    print('selected',[(k,v['case']) for k,v in chosen.items()])
    designs=[config(v1=True,backend='ideal'),config(backend='ideal'),config(v1=True),config()]+[yaml.safe_load((D/(k+'.yaml')).read_text()) for k in chosen]
    jobs=[]
    for j,cfg in enumerate(designs):
        for l in 'BA':
            import copy
            x=copy.deepcopy(cfg)
            x['expert']['mapping']['layout']=l
            x['expert']['buffer']['z_bytes']=1536 if l=='B' else 384
            jobs.append((f'B{j}_{l}',x))
    compare=batch('layout_comparison',jobs,['B4_B','B5_B','B6_B'])
    final=compare[::2]
    assert [r['total_cycles'] for r in final[:2]]==[18604,18517]
    assert final[3]['total_cycles']==layouts[3]['total_cycles']
    for r,v in zip(final[4:],chosen.values()):
        assert r['total_cycles']==v['total_cycles']
        verify(D,r['case'])
    save(D/'v1_v2_v3_comparison.csv',final)
    keys='case layout backend lanes fau_units_per_bank silu_latency silu_ii mul_latency mul_ii private_input_storage_bytes shared_input_storage_bytes local_chunk_storage_bytes activation_storage_bytes z_storage_bytes output_storage_bytes weight_fifo_storage_bytes reduction_buffer_bytes communication_fifo_bytes explicit_register_bytes descriptor_bytes accumulator_bytes total_buffer_bytes extended_resource_budget fp32_reducer_count z_physical_ports input_network_bw'.split()
    save(D/'resource_summary.csv',[{k:r[k] for k in keys} for r in compare])
    save(D/'dram_expert_results.csv',allrows)
    print('PASS sweep',len(allrows),len(front))
if __name__=='__main__':run(Path(sys.argv[1]))
