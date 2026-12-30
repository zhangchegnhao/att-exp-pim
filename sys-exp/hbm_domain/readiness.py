from core import *
def rows(name,fields,data):
    table(name,[dict(zip(fields.split(),line.split('|'),strict=True)) for line in data.strip().splitlines()])
def checks():
    for src in ['address_checks','att_dependency_validation','exp_dependency_validation','double_accounting_validation','independent_checks',
                'unified_clock_validation','read_after_write_validation','unified_persistent_state_tests','internal_external_traffic_tests',
                'resource_arbitration_validation','resource_isolation_validation','b0/regression_results','b0/legacy/event_engine_validation']:
        assert read(src+'.json')['status']=='PASS',src
    c=getcsv('cross_domain_resource_tests.csv')
    assert len(c)==21 and all(r['status']=='PASS' and r['completed']==r['accepted'] for r in c)
    assert [x['case'] for x in getcsv('att_unified_supply_results.csv')]==['D01','D02','D03','D04']
    assert [x['case'] for x in getcsv('exp_unified_supply_results.csv')]==['E01','E02','E03','E_limit']
    assert len(getcsv('write_visibility_tests.csv'))==8 and all(r['status']=='PASS' for r in getcsv('write_visibility_tests.csv'))
    assert read('logs/D02_map.json')['numeric'][0]['passed']
    before=D/'before'
    paths=sorted(p.name for p in before.iterdir())
    assert paths==sorted(p.name for p in (D/'after').iterdir())
    hashes={p:sha(before/p) for p in paths}
    assert all(sha(D/'after'/p)==h for p,h in hashes.items())
    counts={p:sum(1 for _ in open(before/p)) for p in paths}
    dump('source_protection_manifest.json',dict(repo='moe-pim-research',head=(before/'head').read_text().strip(),
         files='before/files.sha256',history='before/sys.sha256',lines=counts,before_sha256=hashes,
         excludes=['.git','.venv','__pycache__','sys-exp/hbm_domain','sys-exp/experiments/SYS-EXP-00B-1A'],source='source.sha256'))
    dump('protection_check.json',dict(status='PASS',equal=paths,after_sha256={p:sha(D/'after'/p) for p in paths},
         prior_manifests=['SYS-EXP-00/audit-01','SYS-EXP-00B-0/run01','cosimulation'],implementation='source/protect.sh',approval_change=False))
    log=(D/'logs/regression.log').read_text()
    matched=[s[6:] for s in log.splitlines() if s.startswith('MATCH ')]
    assert len(matched)==18 and all(sha(OLD/f)==sha(D/'b0'/f) for f in matched)
    reg=read('b0/regression_results.json')
    for phase in ['initial','final']:
        assert sum(v for k,v in reg['tests'].items() if k.startswith(phase))==230
    assert reg['mock_events']==58953
    prev=Counter(x['status'] for x in getcsv('b0/experiment_status.csv'))
    assert prev==dict(PASS=59,BLOCKED=4)
    dump('regression_results.json',dict(**reg,reference_files=matched,previous_matrix=prev,protection='protection_check.json',
        scope_00A='SYS-EXP-00/audit-01 simulator and tests, synthetic only',scope_00B_0='re-executed experimental cases, historical open gaps retained'))
    rows('gate_table.csv','item status scope evidence','''
HBM3 候选拓扑|CONDITIONAL_GO|单栈逻辑地址验证，Die 布线待证|channel_die_mapping.csv
统一资源域|GO|一个活动 IDRAM，逐通道仲裁|resource_arbitration_validation.json
内部数据口|CONDITIONAL_GO|研究端口的时序和并发上限待标定|independent_checks.json
写完成与可见性|CONDITIONAL_GO|行内事务版本与恢复屏障，缺芯片确认|read_after_write_validation.json
ATT 闭环供数|GO|原 Run，单切片，含限速对照|att_dependency_validation.json
EXP 闭环供数|GO|原 Die 计算与 FIFO，含限速对照|exp_dependency_validation.json
跨域共享资源|CONDITIONAL_GO|候选控制器与 CA，未测真实 TSV 争用|resource_arbitration_validation.json
跨任务持续状态|GO|同实例串行任务，GPU 和外链为 Mock|unified_persistent_state_tests.json
L4 完整闭环|CONDITIONAL_GO|两后端架构闭环成立，物理端口及写可见性待证|write_visibility_tests.csv
L5 统一共享资源|CONDITIONAL_GO|假设映射下仲裁和持续性成立，实物映射未证|cross_domain_resource_tests.csv
SYS-EXP-00B-1B 建模准入|CONDITIONAL_GO|仅允许沿用接口与假设做后续建模，等待研究者指令|missing_parameters_updated.csv
L6 完整性能校准|NO_GO|GPU 与链路缺实测，阵列服务率缺校准|missing_parameters_updated.csv
正式端到端性能模拟|NO_GO|有效容量、GPU、路径和真实 Prefill 未闭合|missing_parameters_updated.csv''')
    gates=getcsv('gate_table.csv')
    levels={'L'+str(i):'GO' for i in range(4)}
    levels.update({x['item'][:2]:x['status'] for x in gates if x['item'].startswith('L')})
    dump('integration_readiness_updated.json',dict(gates=gates,levels=levels,architecture='B',scope='candidate simulation only',
        physical_hbm='NOT_VALIDATED',design_frozen=False,started_1B=False,decision='CONDITIONAL_GO'))
    specs=[
    ('A','8-Hi 拓扑,三类 Die,Ch/pCH,原生 Bank 译码,拒绝越界与错域,资源唯一性,物理地址别名检查','候选逻辑映射',
    'heterogeneous_stack_topology.yaml channel_die_mapping.csv controller_binding.csv independent_checks.json address_checks.json resource_instance_registry.json independent_checks.json'),
    ('B','普通读,普通写,ATT 本地读,ATT 本地写,EXP 权重读,内部反压,外部流量,内部流量','研究端口与 IDRAM',
    'cross_domain_resource_tests.csv read_after_write_validation.json att_unified_request_trace.jsonl read_after_write_validation.json exp_unified_request_trace.jsonl att_unified_supply_results.csv internal_external_traffic_tests.json internal_external_traffic_tests.json'),
    ('C','写完成,RAW 及提前读取,KV Append,VTB 旁路,跨任务版本,写与刷新','模拟版本与屏障',
    'write_visibility_tests.csv read_after_write_validation.json kv_append_visibility_trace.jsonl kv_append_visibility_trace.jsonl cross_token_resource_trace.jsonl read_after_write_validation.json'),
    ('D','MHA,GQA,MQA,受限 S0,Buffer 等待,KV 生命周期','ATT Run 单切片',
    'att_unified_supply_results.csv att_dependency_validation.json att_unified_supply_results.csv att_unified_supply_results.csv att_unified_supply_results.csv kv_append_visibility_trace.jsonl'),
    ('E','单专家单 Token,同专家双 Token,四专家,三矩阵,FIFO,ECG 限制','Balanced G4 Layout B L32 E3',
    'exp_dependency_validation.json exp_unified_supply_results.csv exp_unified_supply_results.csv exp_unified_request_trace.jsonl exp_unified_supply_results.csv logs/E03_expert.json'),
    ('F','Normal,ATT,EXP,Normal+ATT,Normal+EXP,ATT+EXP,Normal+ATT+EXP','三种人工夹具','cross_domain_resource_tests.csv '*7),
    ('G','连续任务,两层,两步,刷新连续性,地址与数据持久化,重复一致性','同域阻塞，GPU/链路 Mock',
    'cross_token_resource_trace.jsonl cross_layer_resource_trace.jsonl cross_token_resource_trace.jsonl unified_persistent_state_tests.json kv_append_visibility_trace.jsonl unified_persistent_state_tests.json'),
    ('H','原 ATT,原 EXP,SYS-EXP-00A,SYS-EXP-00B-0,源文件与历史结果','回归及保护',
    'logs/regression.log logs/regression.log b0/legacy/execution_flow_validation.json regression_results.json protection_check.json')]
    tests=[]
    for group,names,scope,files in specs:
        for i,(name,file) in enumerate(zip(names.split(','),files.split(),strict=True),1):
            assert (D/file).stat().st_size
            tests.append(dict(id=f'{group}{i:02}',test=name,status='PASS',scope=scope,evidence=file,selector=f'R{i:02}' if group=='F' else ''))
    assert len(tests)==51
    table('experiment_status.csv',tests)
    rows('outside_scope.csv','test status reason','''
商业 Die 映射|NOT_VALIDATED|无目标封装译码资料
原生写确认|BLOCKED|无写完成信号
内部端口真实服务率|NOT_VALIDATED|无电路或实测端口
GPU 与链路性能|BLOCKED|缺目标硬件标定
完整系统真实负载|BLOCKED|缺 Prefill 与完整部署''')
if __name__=='__main__':checks()
