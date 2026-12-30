from contract import *
from verify3 import digest
import subprocess
a=Path(os.environ['A3']);dest=Path(os.environ['FZ'])
def publish():
 assert not list(dest.iterdir())
 for k in ['status','head','files.sha256','tracked.diff']:assert sha(Q/'before'/k)==sha(a/'before'/k)
 for k,v in read(a/'updated_physical_mapping_validation.json')['immutable'].items():assert sha(k)==v
 for k,h in read(a/'deterministic_reproduction.json')['sha256'].items():assert digest(a/k)==h
 for k in 'port_regression independent_ledger_validation runtime_capacity_validation_v3 updated_ecg_slot_validation updated_physical_mapping_validation regression_results'.split():
  assert digest(a/(k+'.json'))==digest(TMP/'check'/(k+'.json'))
 for k in ['functional','conditional_timing']:assert read(a/(k+'_freeze_readiness_v3.json'))['decision']=='CONDITIONAL_GO'
 for p in X3.rglob('*'):
  if p.is_file():assert sha(p)==sha(a/'source'/p.relative_to(X3))
 shutil.copytree(a,dest/'run03')
 for k in ['files.sha256','protected.sha256','head','status','tracked.diff']:shutil.copy2(Q/'before'/k,dest/k)
 def emit(k,x): (dest/k).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
 def report(k,s):(dest/k).write_text(s+'\n')
 status=dict(FUNCTIONAL_ARCHITECTURE_FREEZE='FROZEN',STRICT_BLOCKING_EXPLORATORY_BASELINE_FREEZE='FROZEN',CONCURRENT_TIMING_MODEL_READINESS='NOT_APPROVED',FORMAL_PERFORMANCE_READINESS='NOT_APPROVED')
 name=dest.name;arch=dict(name=name,architecture='B',clock='SYS-EXP EventEngine',memory='AttAcc modified Ramulator2 HBM3-PIM',stacks=6,die_per_stack=dict(Normal=4,ATT=2,EXP=2),model='Qwen3-30B-A3B',GPU='A100-SXM4-80GB BF16 Mode A',layers=48,per_layer=dict(Hot=96,Cold=32),ATT=['ATT-EXP-06','Layout D','Extended-M6'],EXP=['Balanced G4','Layout B','L32','original E3','original Gate/Up/Down'],PEI={k:yaml.safe_load((a/(k.lower()+'_endpoint_v3_spec.yaml')).read_text()) for k in SIZE},per_kind_slices=96,SRAM_MiB=4.875,fragment_payload_B=512,active_credit_per_slice=1,scope=status,B0=dict(batches=[x['batch'] for x in rows(a/'baseline_timing_results_v3.csv')],strict_serial=True,drain_every_transaction=True,steps=15,grid='u10_b200',link='reference',grade='EXPLORATORY_CONDITIONAL_MODEL_RESULT',assumptions='run03/assumptions.yaml',fit='run03/state_aware_fit.json'))
 for k,p in arch['PEI'].items():
  assert p['active_credits']==1 and p['fragment_B']==512 and (p['rx_buffer_bytes'],p['tx_buffer_bytes'])==SIZE[k] and p['control_budget_bytes']==4096
  p['grade']='FROZEN_FUNCTIONAL'
 assert 96*sum(p['total_sram_bytes'] for p in arch['PEI'].values())==5111808
 report(name+'.yaml',yaml.safe_dump(arch,sort_keys=False))
 emit('frozen_source_manifest.json',dict(root=os.getcwd(),head=(dest/'head').read_text().strip(),run03=str(a),archived='run03/source',dependencies='protected.sha256',repository='files.sha256',excludes=['.git','.venv','__pycache__'],hashes={k:sha(dest/k) for k in ['head','status','tracked.diff','files.sha256','protected.sha256','run03/artifact_checksums.sha256']},source={str(p.relative_to(a)):sha(p) for p in sorted((a/'source').rglob('*')) if p.is_file()},immutable=read(a/'updated_physical_mapping_validation.json')['immutable']))
 emit('frozen_architecture_manifest.json',dict(name=name,date='2026-12-29',authority='研究者在 SYS-EXP FINAL FREEZE & PIPE-EXP-00 第 1、3、4 节明确批准。原候选状态文件作为历史保留。',**status,configuration=sha(dest/(name+'.yaml')),source_manifest=sha(dest/'frozen_source_manifest.json'),scope='freeze_scope.md',regression=read(a/'regression_results.json'),rechecked=['delivery','99 deterministic hashes','event ledger','port arbitration','capacity','deployment','slot limits']))
 def tab(k,r):
  with open(dest/k,'w') as f:
   w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r)
 evidence=[]
 for key,val,grade,file in [('architecture','B / six stacks / 4+2+2 / Mode A','approved','SYS-EXP-00C_run03_report.md'),('mapping','E3 / KV / Hot 96 Cold 32','verified','updated_physical_mapping_validation.json'),('endpoint','96+96 / one credit / 512 B','functional','pim_endpoint_resource_manifest.json'),('capacity','5111808 B peripheral','architectural','runtime_capacity_validation_v3.json'),('area','three proxies','assumption','endpoint_incremental_area_model.csv'),('ports','1RW / 32 B','model','port_regression.json'),('trace','six batches','tagged','functional_execution_validation_v3.json'),('L3','serial only','conditional','fast_system_mode_readiness.json'),('B3','B C D E','sensitivity','communication_scenarios.yaml'),('GPU','1304 missing','grid only','gpu_missing_shape_parameter_mapping.csv'),('B0','six strict runs','conditional','baseline_timing_results_v3.csv')]:
  evidence.append(dict(parameter=key,value=val,grade=grade,source='run03/'+file,sha256=sha(a/file)))
 tab('baseline_parameter_evidence.csv',evidence)
 tab('remaining_validation_gaps.csv',rows(a/'remaining_gaps_v3.csv')[1:])
 report('freeze_scope.md','''# 冻结边界

功能版本接受原 E3、原 PU 和有限 PEI 的架构级容量、地址、端口与生命周期。原生局部与全量标签回放各有证据。面积采用三档代理，实际 SRAM 宏、布线、控制、跨时钟域、功耗与 PVT 待验证，未做版图签核。

B0 限于归档的六批、原假设、每次排空、单信用、严格阻塞的探索性计时。原 K1 敏感性网格只保留作诊断。禁用于并发、跨请求重叠、复杂队列、共享争用或论文性能。GPU Mode A 不模拟内部 Bank 竞争。通信、GPU 插值和缺测、开放行与刷新误差见 run03。全批验证只核对载荷标签和真实路由，GPU-only 稳态重复和真实数值样本待补。并发与创新机制均未批准。''')
 report('SYS-EXP-FINAL_report.md','''# Hetero-PIM-Base-v1 冻结记录

2026 年 12 月 29 日，依据研究者本轮明确授权，功能架构和 B0 严格阻塞探索性时序基线两项已冻结。并发模型与正式性能均未批准。历史候选文件保持原状，批准状态由本目录 frozen_architecture_manifest.json 登记。

复核通过 run01 至 run03 交付校验、99 个确定性结果摘要、1,165,083 个事件、4,480 个生产者 ACK、9 组仲裁、容量与原地址检查。继承六批 276,213 个功能节点、929,523 次信用回收、12,929,280 个槽归位。未重跑压力测试或 GPU 采集。新增 4.875 MiB 为架构预算。面积代理没有芯片签核效力。

[范围](freeze_scope.md) · [证据](baseline_parameter_evidence.csv) · [缺口](remaining_validation_gaps.csv) · [历史报告](run03/SYS-EXP-00C_run03_report.md)。在本目录执行 `sha256sum -c artifact_checksums.sha256` 可核对归档。原仓库及外部依赖按 frozen_source_manifest.json 所列路径核验。SYS-EXP 在此结项。''')
 with open(dest/'artifact_checksums.sha256','w') as f:
  for p in sorted(dest.rglob('*')):
   if p.is_file() and p!=Path(f.name):print(sha(p),p.relative_to(dest),sep='  ',file=f)
 subprocess.run(['sha256sum','--quiet','-c','artifact_checksums.sha256'],cwd=dest,check=True)
if __name__=='__main__':publish()
