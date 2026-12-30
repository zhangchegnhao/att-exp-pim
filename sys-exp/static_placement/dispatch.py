"""Logical fan-out and weighted join. No device submission."""
from common2 import *
class Dispatcher:
    def __init__(self,synthetic=False):
        self.table={}
        prefix='synthetic_' if synthetic else ''
        expected=defaultdict(list)
        for file in ('normal_weight_mapping','expert_weight_fragment_mapping'):
            for x in rows(o/(prefix+file+'.csv')):
                a=int(x['start']);l=int(x['layer_id']);e=int(x['expert_id'])
                if e<0:continue
                n=int(x.get('payload_B') or x['size_B'])
                validate(a,n,x['kind'])
                expected[l,e].append([a,n,int(x['tensor_offset_B']),x['tensor_id']])
        for cold,file in enumerate([prefix+'hot_expert_placement.csv','synthetic_placement_control.csv' if synthetic else 'cold_expert_placement.csv']):
            for x in rows(o/file):
                l,e=int(x['layer_id']),int(x['expert_id'])
                if cold:
                    addrs=[[a,786432,i*786432,tid(l,e,op)] for op in ('gate','up','down') for i,a in enumerate(json.loads(x[op+'_weight_addresses']))]
                else:addrs=json.loads(x['expert_weight_addresses'])
                if not addrs or sorted(addrs)!=sorted(expected[l,e]) or (l,e) in self.table:raise ValueError('directory')
                fields=[decode(a[0]) for a in addrs]
                assert sum(a[1] for a in addrs)==9437184 and {r['stack_id'] for r in fields}=={int(x['stack_id'])}
                if cold:assert all(r['bank_group_id']==int(x['ecg_id']) and r['slice_id']==int(x['slice_id']) for r in fields)
                self.table[l,e]=dict(target_device='Exp-DRAM' if cold else 'GPU',target_stack=int(x['stack_id']),target_die=sorted({r['die_id'] for r in fields}),target_slice=sorted({r['slice_id'] for r in fields}),target_ecg=int(x['ecg_id']) if cold else None,expert_weight_addresses=addrs)
        assert set(self.table)==set(itertools.product(range(48),range(128)))
        for x in rows(o/('synthetic_classification.csv' if synthetic else 'hot_cold_classification.csv')):
            assert (self.table[int(x['layer_id']),int(x['expert_id'])]['target_device']=='GPU')==(x['classification']=='HOT')
    def dispatch(self,choices,origin,phase='Decode'):
        if phase not in ('Decode','Prefill') or type(origin)!=int or not 0<=origin<6:raise ValueError('phase or source')
        if len(choices)!=8 or len({x['expert_id'] for x in choices})!=8:raise ValueError('Top-8')
        group=['request_id','token_id','layer_id','token_step']
        identity=[choices[0][k] for k in group]
        req,tok,l,step=identity
        if type(l)!=int or not 0<=l<48 or type(step)!=int or step<0 or any(type(a) not in (int,str) or a=='' for a in [req,tok]):raise ValueError('ID')
        key=compact([phase]+identity);tasks=[]
        for x in choices:
            e=x['expert_id'];w=x['router_weight']
            if [x[k] for k in group]!=identity or type(e)!=int or not 0<=e<128:raise ValueError('group or expert')
            if type(w) not in (float,int) or not 0<=w<=1:raise ValueError('weight')
            entry=self.table[l,e]
            if not entry['expert_weight_addresses']:raise ValueError('address')
            remote=origin!=entry['target_stack']
            tasks.append(dict(**x,**entry,input_tensor_id=key+'.hidden',output_tensor_id=key+f'.E{e}',depends_on=[key+'.router',key+'.hidden'],requires_fabric=remote,
                path_status='BLOCKED_PREFILL' if phase=='Prefill' and entry['target_ecg'] is not None else 'BLOCKED_UNCALIBRATED' if remote else 'LOGICAL_ONLY'))
        if abs(math.fsum(x['router_weight'] for x in tasks)-1)>1e-6:raise ValueError('unnormalized')
        return dict(tasks=tasks,weighted_combine=dict(output_tensor_id=key+'.combined',inputs=[dict(depends_on=x['output_tensor_id'],router_weight=x['router_weight']) for x in tasks]))
def test():
    d=Dispatcher();syn=Dispatcher(True);results=[];samples=[];seen=set()
    def inputs(req,step,l,ids,ws):
        return [dict(request_id=req,token_id=f'{req}/{step}',layer_id=l,token_step=step,expert_id=e,router_weight=w) for e,w in zip(ids,ws,strict=True)]
    with (o/'dispatch_witness.jsonl').open('w') as stream:
        def execute(handler,source,req,step,l,ids,ws,phase='Decode'):
            obj=handler.dispatch(inputs(req,step,l,ids,ws),0,phase);ts=obj['tasks'];join=obj['weighted_combine']['inputs']
            assert [x['expert_id'] for x in ts]==ids and [x['router_weight'] for x in ts]==ws==[x['router_weight'] for x in join]
            assert [x['depends_on'] for x in join]==[x['output_tensor_id'] for x in ts]
            assert len(ts)==8 and len({x['input_tensor_id'] for x in ts})==1
            for x in ts:
                assert x['output_tensor_id'] not in seen
                seen.add(x['output_tensor_id'])
            cold=sum(x['target_device']=='Exp-DRAM' for x in ts)
            results.append(dict(source=source,phase=phase,request_id=req,token_step=step,layer_id=l,top_k=len(ts),hot=8-cold,cold=cold,stacks=sorted({x['target_stack'] for x in ts}),remote=sum(x['requires_fabric'] for x in ts),weight_sum=sum(ws),weights_preserved=True,join_inputs=len(join),result='PASS'))
            stream.write(compact(dict(source=source,phase=phase,origin_stack=0,**obj))+'\n')
            return ts
        for x in lines(root/'pilot_8x8/router.jsonl'):
            execute(d,'REAL_DECODE_GATE_PILOT',x['token_id'],x['step'],x['layer'],x['expert_ids'],x['expert_weights'])
        assert len(results)==3072 and sum(x['cold'] for x in results)==0
        ws=[v/36 for v in range(1,9)]
        for l in range(48):
            h,c=([e for e in range(128) if d.table[l,e]['target_device']==dev] for dev in ('GPU','Exp-DRAM'))
            for step,ids in enumerate([h[:8],c[:8],h[:4]+c[:4],h[:4]+c[:4],h[4:8]+c[4:8]]):
                ts=execute(d,'SYNTHETIC_ON_PILOT','fixture',step,l,ids,ws)
                assert results[-1]['cold']==[0,8,4,4,4][step]
                if step==0:assert len(results[-1]['stacks'])==6
            ts=execute(d,'SYNTHETIC_ON_PILOT','fixture',5,l,c[:8],ws,'Prefill')
            assert all(x['path_status']=='BLOCKED_PREFILL' for x in ts)
            from expert_die_sim.workload import routes
            for step,ids in enumerate(routes('W2',1024,8,1042+l,128)[:8]):
                execute(syn,'SYNTHETIC_W2','w2',step,l,list(map(int,ids)),ws)
    q=inputs('bad',0,l,c[:8],ws)
    invalid={}
    for k,v in [('layer_id',48),('expert_id',128),('router_weight',float('nan')),('token_step',-1)]:
        invalid[k]=reject(d.dispatch,[dict(x,**{k:v}) for x in q] if k!='expert_id' else [{**q[0],k:v}]+q[1:],0)
    invalid['short']=reject(d.dispatch,q[:-1],0);invalid['duplicate']=reject(d.dispatch,q[:-1]+q[:1],0)
    d.table[l,c[0]]['expert_weight_addresses']=[]
    invalid['address']=reject(d.dispatch,q,0)
    csvout('routing_conservation_report.csv',results)
    summary={}
    for source in sorted(set(x['source'] for x in results)):
        g=[x for x in results if x['source']==source]
        summary[source]=dict(groups=len(g),hot=sum(x['hot'] for x in g),cold=sum(x['cold'] for x in g),remote=sum(x['remote'] for x in g),mixed=sum(0<x['cold']<8 for x in g))
    save('dispatch_validation_results.json',dict(status='PASS',groups=len(results),tasks=len(seen),summary=summary,invalid_rejected=invalid,PREFILL_COLD_EXPERT_EXECUTION='BLOCKED',actual_kernel_dispatch='NOT_VALIDATED',origin_stack='fixture 0',weights='input order, unmodified'))
    save('router_dispatch_schema.json',dict(interface='Dispatcher.dispatch(choices, origin, phase)',input_fields=list(q[0]),output_fields=list(ts[0]),example=dict(tasks=ts[:1],omitted=7),cardinality=8,group='identical request,token,layer,step; distinct integer experts; normalized finite weights',range=dict(layer=[0,47],expert=[0,127],origin=[0,5]),address_tuple=['start_B','payload_B','tensor_offset_B','tensor_id'],weighted_combine='ordered pairs of output tensor ID and original weight',token_id='pilot logical request/step, vocabulary ID unavailable'))
if __name__=='__main__':test()
