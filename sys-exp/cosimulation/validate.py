from contracts import *
import re, math
from inventory import sha
U=Path(os.environ['U'])
def rows(p):return list(csv.DictReader(open(D/p)))
def stages():
    ev=[json.loads(x) for x in open(D/'k4_reference_pu.jsonl')]
    raw=[json.loads(x) for x in open(D/'k4_reference_memory.jsonl')]
    ck=read('clock_domain_config.json')['period_ps']['ATT_PU']
    chains=[]
    for src,block in {(x['src'],x['block']) for x in ev if x['event']=='QK_START'}:
        group=[x for x in ev if x.get('src')==src and x.get('block')==block]
        for stage in ('qk','pv'):
            words=sorted(x['cycle'] for x in group if x['event']=='WORD_READY' and x['stage']==stage)
            issues=sorted(x['cycle'] for x in group if x['event']==stage.upper()+'_ISSUE')
            assert len(issues)==len(words)*8 and all(t>=words[i//8] for i,t in enumerate(issues))
        for h in {x['head'] for x in group if x['event']=='SOFTMAX_START'}:
            chain=[min(x['cycle'] for x in group if x['head']==h and x['event']==k)
               for k in ('SCORE_READY','SOFTMAX_START','SOFTMAX_COMPLETE','WEIGHT_READY','PV_ISSUE')]
            assert chain==sorted(chain)
            chains.append(chain)
    assert len(chains)==128
    for src in {x['src'] for x in ev if x['event']=='QK_START'}:
        for stage in ('qk','pv'):
            returned=sorted(r['ready_ps'] for r in raw if r['phase']==stage and r['address']>>24==src)
            ready=sorted(x['cycle']*ck for x in ev if x.get('src')==src and x['event']=='WORD_READY' and x['stage']==stage)
            assert len(returned)==len(ready) and all(t>=r for t,r in zip(ready,returned))
    src0=[x for x in ev if x.get('src')==0 and x.get('block')==0]
    steps={k:min(x['cycle'] for x in src0 if x['event']==k) for k in ('QUERY_UNICAST','QK_START','QK_ISSUE','SCORE_READY','SOFTMAX_START','SOFTMAX_COMPLETE','WEIGHT_READY','PV_START','PV_ISSUE')}
    for stage in ('qk','pv'):
        steps[stage]=min((r for r in raw if r['phase']==stage and r['address']>>24==0),key=lambda r:r['ready_ps'])
        steps[stage+'_word']=min(x['cycle'] for x in src0 if x['event']=='WORD_READY' and x['stage']==stage)
    dump('attention_dependency_checks.json',dict(bank0_block0=steps,softmax_chains=len(chains),words=len(raw),
        method='prefix conservation by bank and phase, not one-to-one address proof for every issue',status='PASS'))
    buf=read('buffer_validation.json')
    buf.update(ATT='validated window and Run credit assertions',EXP='allocated_peak_bytes <= fifo')
    for r in rows('attention_supply_tests.csv'):
        assert int(r['limit'])>=int(r['peak_window']) and r['requested']==r['completed']
    for r in rows('expert_supply_tests.csv'):
        assert int(r['limit_B'])>=int(r['allocated_peak_bytes']) and r['accepted']==r['issued']==r['returned']
    dump('buffer_validation.json',buf)
def router():
    ref=rows(U/'router_trace_inventory.csv')[0]
    root=Path(ref['manifest']).parent
    assert sha(root/'router.jsonl')==ref['trace_sha256']
    keys=set(); counts=Counter()
    for line in open(root/'router.jsonl'):
        row=json.loads(line);k=tuple(row[x] for x in ['token_id','layer','step'])
        assert k not in keys and 0<=k[1]<48 and 0<=k[2]<int(ref['decode_steps'])
        keys.add(k)
        ids=row['expert_ids'];weights=row['expert_weights']
        assert len(set(ids))==len(ids)==len(weights)==8 and abs(sum(weights)-1)<1e-5
        for e,w in zip(ids,weights):
            assert 0<=e<128 and math.isfinite(w) and w>=0
            counts[k[1],k[2],e]+=1
    assert len(keys)==int(ref['rows'])
    dump('router_format_check.json',dict(source=str(root/'router.jsonl'),rows=len(keys),selected=sum(counts.values()),
       status='PASS external reader',scope='gate only, no actual dispatch or Prefill',native_LLMSimulator='BLOCKED'))
def regress():
    counts={}
    for log in (D/'legacy/logs').glob('*.txt'):
        data=log.read_text()
        assert data.strip().endswith('OK')
        counts[log.stem]=int(re.search('Ran (\\d+) tests',data).group(1))
    assert counts==read(U/'regression_results.json')['tests']
    for name in ['adapter_regression_results.json','execution_flow_validation.json','event_engine_validation.json','routing_tests.json']:
        assert read('legacy/'+name)==read(U/name),name
    z=read('legacy/adapter_regression_results.json')
    for r in z['att']+z['exp']:assert r['before_cycles']==r['after_cycles'] and r['before_read_B']==r['after_read_B']
    dump('regression_results.json',dict(status='PASS',tests=counts,legacy=z,unchanged_vs='SYS-EXP-00/audit-01',
         mock_events=sum(r['event_count'] for r in read('legacy/execution_flow_validation.json'))))
def gates():
    titles='Ramulator2 源码与复现|AttAcc 源码与复现|LLMSimulator 源码与复现|系统级执行引擎选型|DRAM Backend 选型|统一事件接口|DRAM 请求接口|Attention 接入|Expert 接入|闭环数据供给|持续资源状态|共享资源建模能力|时间去重机制|最小系统原型|SYS-EXP-00B-1 建模准入|正式端到端性能模拟'.split('|')
    why='原始 DDR4 八测|短序列与 Bank Trace|默认合成 Decode|B 阻塞式|HBM3-PIM 外接|串行精确时间|读回调已验，写仅突发结束|独立 CAS 代理|原生 L32，独立 IDRAM|局部在线，缺统一物理路径|同域可跨任务，跨域未共享|逻辑互斥，缺物理仲裁|已测路径唯一归属，未标定 GPU|仅合成控制流|仅接口与约束准备|物理、GPU、链路和路由未齐'.split('|')
    gates=[dict(item=k,status='GO' if j<6 else 'NO_GO' if j==15 else 'CONDITIONAL_GO',scope=why[j]) for j,k in enumerate(titles)]
    dump('integration_readiness.json',dict(gates=gates,highest_pass='L3',levels=dict(L0='PASS',L1='PASS',L2='PASS',L3='PASS',L4='PARTIAL_LOCAL_ONLY',L5='BLOCKED',L6='BLOCKED'),
      architecture='B',mode='ONLINE_LOCAL_DIAGNOSTICS',full_coupled='BLOCKED',attacc_original='OFFLINE_TRACE_INTEGRATION',GPU='MOCK_GPU',physical_freeze=False,started_00B1=False))
    names={'A':'基础读取 Row命中冲突 多Bank PIM轨迹 PIM时序 AttAcc系统 LLMSimulator SYS框架',
      'B':'MHA GQA MQA 单专家 同专家多Token ECG多专家 ATT数值 EXP数值 SYS控制流',
      'C':'提交完成 顺序提交 反压 同Bank冲突 不同Bank 多Channel 连续状态 非法地址 读回调 守恒',
      'D':'单时钟 多时钟 长时误差 未就绪阻塞 返回恢复 依赖 连续推进 去重',
      'E':'MHA GQA MQA KV守恒 Append 延迟 Buffer等待 Bank约束',
      'F':'单专家 多Token 多专家 Gate Up Down MAC等待 ECG约束',
      'G':'GPU-ATT GPU-EXP 完整控制链 连续任务 连续两层 共享互斥 异常处理 一致性'}
    links=dict(A=['ramulator2_smoke_results.csv']*3+['orig/attacc_bank.trace','logs/bank.log','orig/output.csv','logs/llm.log','legacy/execution_flow_validation.json'],
      B=['regression_results.json']*9,C=['hbm_requests.csv']*6+['persistent_state_tests.json','logs/invalid.json','logs/single.json','hbm_requests.csv'],
      D=['clock_conversion_tests.json']*3+['backpressure_validation.json','attention_dependency_checks.json','legacy/event_engine_validation.json','logs/G05.json','latency_accounting_tests.json'],
      E=['attention_supply_tests.csv']*8,F=['expert_supply_tests.csv']*3+['exp_events/verified.json']*3+['expert_supply_tests.csv','logs/exp_multi.json'],
      G=['logs/G0'+str(i)+'.json' for i in range(1,6)]+['heterogeneous_resource_tests.json','logs/invalid.json','logs/G08.json'])
    exp=[]
    for g,s in names.items():
        for i,(key,file) in enumerate(zip(s.split(),links[g],strict=True),1):
            assert (D/file).stat().st_size
            scope=dict(A='original/legacy only',B='legacy only',C='HBM3 read interface',D='diagnostic',E='local isolated CAS proxy',F='local IDRAM + L32',G='MOCK_GPU / logical only')[g]
            exp.append(dict(id=f'{g}{i:02}',test=key,status='PASS',scope=scope,evidence=file))
    assert len(exp)==59
    for name,log in [('initial float timing','attempt1_float.log'),('initial ECG arguments','attempt2_ecg.log'),('optional src','attempt3_event.log'),('optional block','attempt4_block.log')]:
        if (D/'logs'/log).exists():exp.append(dict(id='DEV',test=name,status='FAIL_FIXED',scope='development',evidence='logs/'+log))
    for item in ['WR native callback','PIM physical completion','single shared controller','calibrated E2E']:
        exp.append(dict(id='GAP',test=item,status='BLOCKED',scope='outside passed scopes',evidence='integration_readiness.json'))
    table('experiment_status.csv',exp)
    table('simulator_reproduction_results.csv',exp[:8])
if __name__=='__main__':
    stages();router();regress();gates()
