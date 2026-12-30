from util_final import *
def lines0(txt):return [r.split('|') for r in txt.strip().splitlines()]
accept=lines0("""真实 GPU 数据完整性|GO|gpu_data_integrity_report.json|归档与分区
真实画像导入|GO|profile_count_validation.json|仅 PROFILE Decode
Hot/Cold 分类|GO|classification_identity_validation.json|固定样本与排序
E3 真实静态部署|GO|e3_placement_validation.json|原频率目标
全模型物理部署|GO|address_alias_validation.json|六栈架构地址
容量验证|CONDITIONAL_GO|updated_capacity_validation.json|三场景声明预算
A100 性能模型导入|GO|gpu_import_schema_validation.json|分开保留主机同步
GPU 查表覆盖率|CONDITIONAL_GO|gpu_latency_readiness.json|仅匹配的核与插值
Prefill Trace|GO|prefill_trace_validation.json|60 批
Decode Trace|GO|decode_trace_validation.json|每批 15 步
实际 Expert Dispatch|GO|dispatch_conservation_validation.json|逻辑归位
BF16 权重兼容性|GO|router_weight_compatibility_tests.json|原值逐位一致
GPU 工作区复核|CONDITIONAL_GO|runtime_capacity_validation.json|缺库峰值拆分
Workload Adapter|GO|full_model_dependency_validation.json|离线依赖
原 ATT 后端兼容性|CONDITIONAL_GO|att_real_workload_local_validation.json|单上下文
原 EXP 后端兼容性|CONDITIONAL_GO|exp_real_workload_local_validation.json|受限调用
Prefill 冷专家执行准备|NO_GO|prefill_cold_expert_readiness.json|仅局部 P2
时间去重|GO|gpu_latency_double_counting_tests.json|Mode A 单元与接口
历史回归|GO|regression_results.json|两轮及确定性子集""")
for _,_,f,_ in accept:assert (R/f).is_file(),f
write('acceptance.csv',[dict(item=i,status=s,evidence=f,scope=q) for i,s,f,q in accept])
g='GO';c='CONDITIONAL_GO';n='NO_GO'
stages={'SYS-EXP-00B-2 COMPLETION':c,'SYS-EXP-00B-3 COMPLETION':c,'SYS-EXP-00B-4 COMPLETION':g,'SYS-EXP-00B-FINAL COMPLETION':c,'SYS-EXP-00C IMPLEMENTATION READINESS':c,'FORMAL END-TO-END PERFORMANCE READINESS':n}
save('integration_readiness_final.json',dict(acceptance={i:s for i,s,f,q in accept},A_data={accept[i][0]:accept[i][1] for i in [0,1,2,3,6,8,9,10,13]},B_deployment=dict(Normal=c,ATT=g,EXP=g,weight_uniqueness=g,static_bank=g,KV_static=g,workspace=c),C_execution=dict(GPU_coverage=c,ATT=c,EXP=c,multi_context=n,prefill_cold=n,communication_interface=c,six_stack_timing=n,ownership=g,graphs=g),**{'00C_IMPLEMENTATION_READINESS':c,'00C_TIMING_EXECUTION_READINESS':n,'FORMAL_END_TO_END_PERFORMANCE_READINESS':n,'HETERO_PIM_BASE_FREEZE_READINESS':n},stages=stages,limits='off-line development only. B4 refers to input contract only.',frozen=False,next_started=False))
missing=lines0("""GPU 算子与索引|逐形状表及原 HF 源码|位置编码、索引及权重转换计时，Norm 和逐专家合并实现对齐|GPU 时间|是，或同平台原始记录
插值尾误差|224 个 B 留出|真实高频形状独立复测与误差标准|GPU 时间可信度|是，或已有匹配测量
PIM 线格式|GPU BF16，PU FP16 入 FP32 出|转换位置、格式批准和匹配形状计时|ATT 与 EXP 路径|GPU 侧计时需实测
物理通信|逻辑接口、共享敏感性|控制包、端点可见性、排队与同步标定|跨栈、GPU 与 PIM|普通 GPU 单独不足
六栈时序|独立局部域|共享控制器、TSV、刷新、跨栈仲裁联动验证|全系统时序|否，需硬件证据
多上下文|静态 KV 与单上下文排空|切换、恢复、VTB 和持久状态协议|多请求与跨层|否
EXP 有限队列|外部 16 项夹具及真实小组|设备信用、背压、长组归位与溢出|P2 完整执行|否
数值等价|合成回归与真实路由|匹配激活、权重及参考输出|模型数值|可用离线参考样本
工作区|12 对 Hook 与普通峰值|库、通信暂存和分配器同一时刻高水位|运行容量|是，或匹配内存轨迹
封装与签核|三场景解析面积容量|实际面积、可用容量、两类 PU 与拓扑签核|物理冻结|否
GPU-only 基准|各单批，K1 冷启动|预热与多次重复|论文加速比|是，或匹配重复测量""")
write('missing_parameters_final.csv',[dict(parameter=a,required_by=d,current_status='BLOCKED',existing_evidence=b,missing_evidence=c0,impact=d,blocking_level='FORMAL',blocks_00C_development='NO',blocks_formal='YES' if a!='GPU-only 基准' else 'SPEEDUP_ONLY',new_GPU_needed=e,recommended_resolution='独立核验'+c0) for a,b,c0,d,e in missing])
checks=lines0("""原始数据完整性|gpu_archive_checksum_validation.json
历史保护|protection_check.json
PROFILE 画像|profile_count_validation.json
分类一致性|classification_identity_validation.json
E3 部署|e3_placement_validation.json
全模型地址|address_alias_validation.json
声明预算逐 Bank|updated_capacity_validation.json
A100 导入|gpu_import_schema_validation.json
算子覆盖率清点|gpu_latency_coverage_by_workload.csv
双阶段 Trace|router_trace_import_manifest.json
Dispatch 守恒|dispatch_conservation_validation.json
BF16 兼容|router_weight_compatibility_tests.json
真实负载分布|physical_ecg_workload_distribution.csv
工作区敏感性|workspace_capacity_sensitivity.csv
全模型图|full_model_dependency_validation.json
局部时序|att_real_workload_local_validation.json
Mode A 冲突拒绝|gpu_latency_double_counting_tests.json
回归与重复|deterministic_reproduction.json
准入清点|integration_readiness_final.json""")
out=[dict(group=chr(65+i),test=a,status='PASS',evidence=b) for i,(a,b) in enumerate(checks)]
for group,name,state,f in [('I','完整 GPU 计时','BLOCKED','gpu_unsupported_shapes.csv'),('N','物理工作区峰值','NOT_VALIDATED','runtime_capacity_validation.json'),('P','EXP 独立小组','PASS','exp_real_workload_local_validation.json'),('P','真实数值','NOT_VALIDATED','numeric_validation_evidence_register.json'),('P','完整 P2','BLOCKED','prefill_cold_expert_readiness.json'),('Q','物理链路','NOT_VALIDATED','communication_accounting_validation.json'),('S','六栈时序','BLOCKED','missing_parameters_final.csv')]:out.append(dict(group=group,test=name,status=state,evidence=f))
assert all((R/r['evidence']).is_file() for r in out)
write('experiment_status.csv',out)
