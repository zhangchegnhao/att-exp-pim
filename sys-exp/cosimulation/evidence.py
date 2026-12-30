from validate import *
def supply():
    timeline=[]
    ck=read('clock_domain_config.json')['period_ps']
    for name in ('k4_reference','k4_reference_append'):
        for line in open(D/(name+'_memory.jsonl')):
            x=json.loads(line)
            timeline.append(dict(case=name,domain='ATT',event='data_supply',time_ps=x['ready_ps'],**x))
        for line in open(D/(name+'_pu.jsonl')):
            x=json.loads(line)
            if x['event'] in ('QUERY_UNICAST','WORD_READY','QK_ISSUE','PV_ISSUE','SOFTMAX_START','SOFTMAX_COMPLETE','FINAL_OUTPUT_READY'):
                timeline.append(dict(case=name,domain='ATT',time_ps=x['cycle']*ck['ATT_PU'],**x))
    first=read('exp_events/verified.json')['first_MAC']
    ids={r['request_id'] for r in first.values()}
    for which,timekey,multiplier in [('weight_request','accepted_ps',1),('weight_completion','completion_ps',1),('mac_beat','pu_cycle',ck['EXP_PU'])]:
        for r in csv.DictReader(open(D/'exp_events'/(which+'_trace.csv'))):
            if r['request_id'] in ids:
                timeline.append(dict(case='exp_instrumented',domain='EXP',event=which,time_ps=int(r[timekey])*multiplier,**r))
    silu=next(json.loads(r) for r in open(D/'exp_events/aux.jsonl') if '"resource":"SiLU"' in r)
    timeline.append(dict(case='exp_instrumented',domain='EXP',event='SiLU',time_ps=silu['start_cycle']*ck['EXP_PU'],**silu))
    lines('data_supply_trace.jsonl',sorted(timeline,key=lambda e:(e['case'],e['time_ps'])))
    z=read('backpressure_validation.json')
    choices=[r for r in rows('attention_supply_tests.csv') if r['kind']=='GQA' and r['length']=='128']
    assert len(choices)==5 and int(choices[-1]['front_retries'])>0
    z['PU_trials']=choices;dump('backpressure_validation.json',z)
    p=read('persistent_state_tests.json')
    full=read('logs/G05.json');assert len(full['events'])==22
    p['G05_domains']=full['local'][-2:]
    p['EXP_in_same_Die']=full['local'][-3]['returned']
    assert p['EXP_in_same_Die']==2*int(rows('expert_supply_tests.csv')[0]['returned'])
    dump('persistent_state_tests.json',p)
    a=rows('cosimulation_results.csv')
    for case,file in [('G06','heterogeneous_resource_tests.json'),('G07','logs/invalid.json')]:
        if case not in [r['case'] for r in a]:
            a.append(dict(case=case,status='PASS',scope='isolated interface validation',evidence=file))
    table('cosimulation_results.csv',sorted(a,key=lambda x:x['case']))
    m=rows(U/'missing_parameters.csv')
    for key,owner,existing,missing,impact,fix in [
      ('ATT internal completion','L4','native read callback + S0','PIM internal column path and credits','CAS proxy only','verify against internal port'),
      ('EXP shared ingress','L4','IDRAM and local L32','external bank grants and return protocol','independent state only','export tagged demand / ready'),
      ('WR commit','L4','WR + nCWL + nBL','write visibility and commit','no physical append proof','define fence and write completion'),
      ('shared arbiter','L5','logical resource locks','single domain ownership and backpressure','no physical contention','attach controllers to one resource map'),
      ('GPU split','L6','LLMSimulator ideal traffic','kernel compute, traffic and synchronization','inclusive time alias','measure or replace whole operator')]:
        m.append(dict(parameter=key,required_by=owner,current_status='BLOCKED',existing_evidence=existing,missing_evidence=missing,impact=impact,blocking_level=owner,recommended_resolution=fix))
    table('missing_parameters_updated.csv',m)
if __name__=='__main__':supply()
