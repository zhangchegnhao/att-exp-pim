from waves import *
from workload_adapter import Workload
import gzip
def audit():
 w=Workload(FINAL,SRCGPU);audit=[];weight=[];rows0=[];layer=[];functions=rows(A3/'functional_batches_v3.csv')
 for r in functions:
  batch=r['batch'];ordered=A3/(batch+'_ordered.csv');assert sha(ordered)==r['trace_sha256']
  gnodes=0
  for s in range(16):
   graph=w.build_layer_task_graph(batch,s)
   assert w.validate_task_dependencies(graph);gnodes+=len(graph['nodes'])
  assert gnodes==int(r['nodes'])
  groups=defaultdict(Counter);per=defaultdict(list);previous=0;last=None;stats=Counter()
  for x in csv.reader(open(ordered)):
   if x[3]=='EXP':
    s,nd,l,st,sl,g,z,n,e=map(int,x[:3]+x[4:]);per[s,l].append(n)
    groups[s,l][st,sl]+=n
    weight.append(dict(batch=batch,step=s,layer=l,expert=e,node=nd,st=st,sl=sl,g=g,slot=z,rows=n,weight_B=n*9437184,repeat_B=(n-1)*9437184,cross_token_reuse=False,source='E3 + run03 tagged dispatch + PU row counters'))
  with gzip.open(A3/(batch+'_intervals.csv.gz'),'rt') as f:
   lines=csv.reader(f);next(lines)
   for x in lines:
    t=int(x[8]);assert t==previous;previous=int(x[11])
    if x[4]=='EXP':assert int(x[19])==9437184;stats['cold']+=1
    if last and x[5]!='GPU' and last[5]!='GPU' and x[4]==last[4] and last[1:2]+last[3:4]==x[1:2]+x[3:4] and x[5:7]!=last[5:7]:
     stats[x[4]+'_different_slice_adjacent']+=1
    last=x
  assert stats['cold']==int(r['cold'])
  audit.append(dict(batch=batch,graph_nodes=gnodes,linear_edges=gnodes-16,step_barriers=15,intervals=int(last[0])+1,end_ps=previous,overlap_ps=0,issued_queue_ps=0,peak_simultaneous_pim=1,**stats))
  for s in range(16):
   for l in range(48):
    u=groups[s,l];ns=per[s,l]
    layer.append(dict(batch=batch,step=s,layer=l,groups=len(ns),rows=sum(ns),slices=len(u),largest_group=max(ns,default=0),busiest_slice_rows=max(u.values(),default=0),distribution=' '.join(f'S{st}.{sl}={n}' for (st,sl),n in sorted(u.items()))))
  for phase,test in [('Prefill',False),('Decode',True)]:
   z=[x for x in layer if x['batch']==batch and bool(x['step'])==test]
   nr=sum(x['rows'] for x in z);n=sum(x['groups'] for x in z);mx=sum(x['busiest_slice_rows'] for x in z)
   rows0.append(dict(batch=batch,phase=phase,groups=n,rows=nr,max_group=max(x['largest_group'] for x in z),weight_B=nr*9437184,repeated_B=(nr-n)*9437184,row_wave_floor=mx,imbalance_floor_pct=100*mx/nr,zero_cold_layers=sum(x['groups']==0 for x in z),dual_layers=sum(x['slices']==2 for x in z),peak_slices=max(x['slices'] for x in z)))
  print(batch,gnodes,flush=True)
 assert sum(x['rows'] for x in rows0)==711123
 write('b0_serialization_audit.csv',audit);write('weight_traffic_analysis.csv',rows0);write('cold_groups.csv',weight);write('layer_skew.csv',layer)
 inv=[]
 for s in """跨层和生成步|数据与软件|同一请求前层残差、采样和下一步输入不可越过。整批同步另有保守性|final_integration/workload_adapter.py build_layer_task_graph
独立 Stack|软件|Stacks.complete 推进所有域，前驱默认为 last。独立 issue 可同一时刻开始|runtime_00c/multi_stack_runtime.py
独立 ATT 片|软件|不同请求顺序交付，串行资源锁住全部片。相同片要求排空 VTB|runtime_00c_run03/model3.py Clock 和 State
独立 EXP 片|软件|先热后冷，每组 cast、逐行 PEI、回转。全局 serial 和 port_free 阻止其他片|runtime_00c_run03/system3.py System.run
同片 ECG|端点|四个 ECG 各有 Bank 和等待队列，任务管理器允许独立就绪。共享 Fabric 与单 PEI 信用不允许两个外部活动行|expert_die_sim/task_manager.py Die 和 endpoint3.py grant
同专家多行|端点与计算|每行重启原任务，原 4 Bank、Gate/Up/SiLU/Mul/Down 与权重 FIFO 允许内部重叠，无跨行权重保留|expert_sim/simulator.py 和 computing_group.py
全局信用|软件|Endpoint 按栈片各有一个信用。全局一次一个源于图和串行时钟|runtime_00c_run03/functional.py Candidate.ep
GPU→ATT→Router→Expert→Combine|数据与软件|同 Token 真实依赖，跨请求同步、热冷屏障和整层汇合固定|final_integration/workload_adapter.py
显式传输|物理模型|GPU.shared、栈 Base、通道 CA、控制器和 PC DQ/TSV 有共享关系。B1 固定串行收发|calibration/communication_adapter.py""".splitlines():
  inv.append(dict(zip(['boundary','reason','finding','source'],s.split('|'))))
 write('artificial_serialization_inventory.csv',inv)
 save('hardware_parallelism_constraints.json',dict(stack_count=6,channels_per_stack=16,PC_per_channel=2,slices_per_channel=4,banks_per_slice=16,ECG_per_EXP=4,credit_per_slice=1,active_context_per_ATT=1,per_layer_peak_EXP_slices=max(x['slices'] for x in layer),per_kind_total_slices=96,physical='CA and refresh per channel, DQ/TSV per PC, S0 per ATT slice, L32 per bank, shared GPU and stack ports',B1='fixed head per slice; two independent channels maximum, no simultaneous transfer or same-channel PU pair',domain='hbm_domain/topology.yaml + runtime_00c_run03/contract.py',frozen=sha(FZ/'artifact_checksums.sha256')))
if __name__=='__main__':audit()
