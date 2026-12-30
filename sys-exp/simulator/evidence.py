"""Cross-check archived measurements with their manifests, never replay altered inputs."""
from io_utils import *
from audit import verify
from collections import Counter
from math import isfinite
from statistics import mean,median
from itertools import product

def attention():
    history={r['batch']:r for r in read(A/'calibration/history.json')}
    chain=[]
    for p in sorted(Path('att_dram/results').glob('*/*/manifest.json')):
        m=read(p)
        root=p.parent
        cfg=root/'config_snapshot.yaml'
        assert config(cfg) and m['passed']
        batch=str(root.relative_to('att_dram/results'))
        src=verify(Path(),m['source_sha256'])
        data=verify(root,m['output_sha256'])
        assert not data['different']
        if root!=A:
            h=history[batch]
            assert h['manifest']==sha(p) and sorted(src['different'])==sorted(h['source_differences'])
        canonical=root==A or history[batch]['canonical']
        assert not canonical or not src['different']
        chain.append(dict(batch=batch,canonical=canonical,config_sha256=sha(cfg),source=src,outputs=data,
                          report=str(next(root.glob('*report.md'))),manifest_sha256=sha(p)))
    assert len(chain)==8
    summary=read(A/'validation_summary.json')
    status=read(A/'freeze_status.json')
    assert summary==status['verified'] and summary['passed']
    num=rows(A/'raw/selected_numeric.csv')
    assert all(r['passed']=='True' and not int(r['failed_elements']) for r in num)
    write('att_dram_freeze_candidate.json',dict(candidate_only=True,formal_freeze='NO_GO',bundle=str(A),
          source_status=status,history=chain,selected_numeric=num,selected_replay=rows(A/'raw/selected_replay.csv'),
          excluded_incomplete=[str(p) for p in A.parent.iterdir() if p.is_dir() and not (p/'manifest.json').exists()],
          audit_log='logs/att-audit.txt'))

def experts():
    summary=read(E/'summary.json')
    cases={r['case']:r for r in rows(E/'resource_summary.csv')}
    assert len(cases)==summary['cases']==185 and sum(int(r['tasks']) for r in cases.values())==summary['tasks']
    assert all(r['status']=='PASS' for r in cases.values())
    out=[]
    for r in rows(E/'candidate_architectures.csv'):
        g=int(r['g'])
        z=cases[r['case']]
        for key in ['trace_hash','g','s','e','mapping','w','mode','layout','status']:
            assert z[key]==r[key]
        p=P/f"cases/multi_{r['s']}_G{g}.json"
        hw=read(p)['params']
        cap={v['loss_percent']:int(v['max_resident']) for v in rows(E/'capacity_results.csv')
             if v['layout']==r['layout'] and int(v['banks_per_expert'])==g}
        assert int(z['native_physical_weight_payload_bytes'])==int(z['tasks'])*9437184
        assert int(z['native_macs'])==int(z['tasks'])*4718592
        assert cap['0']==int(r['capacity']) and hw['lanes']==32
        out.append(dict(role=r['role'],objective=r['criterion'],workload=r['w'],arrival=r['mode'],strategy=r['e'],
            layout=r['layout'],supply=r['s'],ecg_width=g,ecg_count=16//g,span='two BG' if g==8 else 'within BG',
            topology='Ch0/pCH0/Ra0 4 BG x 4 Banks',PU=16,lane_per_PU=hw['lanes'],total_lanes=16*hw['lanes'],
            GHz=1,DRAM_ps=769,precision='FP16 weights/input FP32 accumulator/output',
            pipeline='shared Gate/Up -> SiLU 64/64 -> MUL 4/64 -> Down; GU4 Down16',
            input_per_PU_B=4096,weight_FIFO_B=hw['fifo'],activation_B=8,output_slots='2 x 64 B',
            Z_port_Bpc=hw['z'],Z_total_B=r['z_bytes'],private_other_B=r['private_other_bytes'],endpoint_B=r['staging'],
            output_tile_B=r['output_tile_B'],bank_Bpc=hw['rate'],active_per_BG=hw['active'],aggregate_BG_Bpc=hw['aggregate'],
            intra_Bpc=r['intra'],inter_Bpc=r['inter'],weight_B_per_task=9437184,
            observed_weight_B_per_PU_tick_all_banks=int(r['supply_bytes'])/int(r['makespan']),
            physical_area_mm2='MISSING',effective_die_B='BLOCKED',logical_bank_B=16777216,
            resident_fixture=16,max_residents_loss_0_10_20_30='/'.join(str(cap[str(l)]) for l in (0,10,20,30)),
            finite_tasks_s=r['finite_rate'],group_mean_ns=r['mean_token_group_latency'],group_p95_ns=r['p95_token_group_latency'],
            service_mean_ns=r['mean_service'],load_cv=r['load_cv'],mac_busy_fraction=r['mac_busy'],lane_util_fraction=r['mac_util'],
            passed='case counters and capacity; Phase B suite B0-B7',failed_reported='none for case',
            unverified='P99; long run; silicon; full model; real routing; hot/cold; GPU integration',
            case=r['case'],source=str(E/'candidate_architectures.csv'),hardware_source=str(p),trace_sha256=r['trace_hash']))
    table('exp_dram_candidate_comparison.csv',out)
    table('exp_seed_evidence.csv',rows(E/'seed_summary.csv'))

def gpu():
    root=R.parents[2]/'results/a800_timing_memory_v1'
    if not root.is_dir(): return []
    assert sha(root/'summary.csv')=='ea677f49c8bcd1ed8af61870a6634ee5fa73ad74e5282628c7122d9320cee7d7'
    out=[]
    for r in rows(root/'summary.csv'):
        folder=root/r['case']
        m=read(folder/'manifest.json')
        assert sha(folder/'manifest.json')==r['manifest_sha256'] and not verify(folder,m['outputs'])['different']
        t=read(folder/'timing.json')
        mem=read(folder/'memory.json')
        b,n=int(r['batch_size']),int(r['context_length'])
        assert len(mem)==9 and len(t['decode_ms'])==8 and float(r['prefill_ms'])==t['prefill_ms']
        assert sorted(t['decode_ms'])[4]==float(r['decode_median_ms'])
        assert sha(R/('kv_'+r['case'])/'prompts.jsonl')==r['prompt_sha256']
        for i,x in enumerate(mem):
            assert x['kv_cache_bytes']==(n-1+i)*b*48*4*128*4
        out.append(dict(**r,revision=m['model']['revision'],device=m['device']['name'],prefill_tokens=n-1,
                        python_median_ms=median(t['decode_ms']),source=str(folder),KV_formula_checks=len(mem)))
    table('gpu_historical_checks.csv',out)
    return out

def trace():
    out=[]
    dispatch=[]
    if R.is_dir():
        cfg=read(R.parents[2]/'configs/models/qwen3_30b_a3b.json')
        assert all(v==config(M)['model'][k] for k,v in cfg.items() if k in config(M)['model'])
    for p in sorted(R.glob('*/manifest.json')):
        m=read(p)
        w=m['workload']
        b,s=w['batch_size'],w['decode_steps']
        model=m['model']
        assert (model['name'],model['num_hidden_layers'],model['num_experts'],model['num_experts_per_tok'])==('Qwen3-30B-A3B',48,128,8)
        raw=p.parent/m['trace_file']
        prompts=p.parent/m['prompts']['file']
        assert sha(raw)==m['trace_sha256'] and sha(prompts)==m['prompts']['sha256']
        ids={json.loads(line)['request_id'] for line in prompts.read_text().splitlines()}
        assert len(ids)==b
        seen=set()
        lengths={}
        counts=Counter()
        error=0
        for line in raw.read_text().splitlines():
            x=json.loads(line)
            key=(x['token_id'],x['step'],x['layer'])
            assert key not in seen
            seen.add(key)
            n=x['context_length']-1-key[1]
            assert n>0 and lengths.setdefault(key[0],n)==n
            experts=x['expert_ids']
            weights=x['expert_weights']
            assert len(experts)==len(set(experts))==len(weights)==8
            assert all(type(e)==int and 0<=e<128 for e in experts) and all(isfinite(v) and 0<=v<=1 for v in weights)
            error=max(error,abs(sum(weights)-1))
            counts.update((key[2],e) for e in experts)
        assert seen==set(product(ids,range(s),range(48))) and error<1e-6
        assert sum(counts.values())==b*s*48*8
        dispatch.extend(dict(trace=p.parent.name,layer=l,expert=e,gate_selections=count) for (l,e),count in sorted(counts.items()))
        out.append(dict(trace=p.parent.name,model=model['name'],revision=model['revision'],dtype=model['dtype'],
            attention='GQA 32/4 d128',shared_experts=0,layers=48,experts=128,K=8,B=b,input_lengths=sorted(lengths.values()),
            decode_steps=s,output_tokens_saved='MISSING',greedy_predictions_including_prefill=1+s,
            prefill='no routes; unchunked padded call',terminal_probe='no separate flag or probe in script',
            eos='fixed steps',split=w['split'],dataset=w['dataset'],profile_isolation='NOT VALIDATED',
            router='FP32 softmax top8 normalized',max_sum_error=error,dispatch='gate-derived only',
            rows=len(seen),selections=sum(counts.values()),manifest=str(p),manifest_sha256=sha(p),
            trace_sha256=sha(raw),prompt_sha256=sha(prompts),status='PASS structure only'))
    if out:
        table('router_trace_inventory.csv',out)
        table('router_gate_counts.csv',dispatch)
    gem=Path.home()/'gem5/experiments'
    other=[]
    for root in [gem/'router_trace_pilot_task04/restored/results',gem/'router_trace_task05/restored/final-001/results']:
        for p in sorted(root.rglob('model_inventory.json')):
            if not (p.parent/'config.json').is_file():continue
            cfg=read(p.parent/'config.json')
            m=read(p)['provenance']
            other.append(dict(source=str(p),model=m['model_id'],revision=m['revision'],B=cfg['batch_sizes'],prompt=cfg['prompt_length'],
                outputs=cfg['decode']['output_tokens'],chunk=cfg['decode']['prefill_chunk'],probe=cfg['decode']['terminal_probe'],
                mode=cfg['decode']['mode'],manifest_hash=sha(p),complete=(p.parent/'COMPLETED.json').is_file()))
    if other:table('other_trace_protocols.csv',other)
    print('Qwen3',len(out),sum(x['rows'] for x in out),sum(x['selections'] for x in out),'other protocols',len(other))

if __name__=='__main__':
    attention()
    experts()
    gpu()
    trace()
