from contract import *
def mdtable(names,values):
 return '\n'.join('|'+'|'.join(str(c) for c in row)+'|' for row in [names,['---']*len(names),*values])
def num(x):return f'{float(x):,.3f}'
def main():
 assert j('regression_results')['status']=='PASS'
 for f in ['pim_endpoint_architecture.md','state_aware_system_model_spec.md']:shutil.copyfile(X3/f,Q/f)
 results=data('baseline_timing_results_v3');res=data('baseline_resource_statistics_v3')
 fun=j('functional_execution_validation_v3');fit=j('fast_system_mode_readiness');tim=j('full_system_timing_validation_v3')
 wall=data('full_simulator_cost');target=j('gpu_package_checks');det=j('deterministic_reproduction')
 assert len(results)==6 and fit['passed'] and tim['status']==fun['status']=='PASS' and det['files']>=85
 grades=[
 ('EXP_ENDPOINT_IMPLEMENTATION','GO','逐行、四 ECG、布局 B 分段重排、延迟 ACK 和 2903 行最大组通过'),
 ('ATT_ENDPOINT_IMPLEMENTATION','GO','按需交付，1/2/4 Context、RAW、VTB 排空与 32 头回收通过'),
 ('ENDPOINT_PHYSICAL_RESOURCE_CLOSURE','GO','在已登记端口、地址、信用和容量的架构模型范围内闭合'),
 ('UPDATED_AREA_CAPACITY_VALIDATION','GO','三档面积代理检查通过，原 E3 和 KV 地址全部保留'),
 ('FULL_SYSTEM_FUNCTIONAL_EXECUTION','GO','六批真实路由与带标签载荷通过，无端点残留'),
 ('FUNCTIONAL_BASE_FREEZE','CONDITIONAL_GO','候选可提交研究者审批，需认可接口和物理代理假设'),
 ('STATE_AWARE_SYSTEM_MODEL_READINESS','CONDITIONAL_GO','只适用单信用严格阻塞和已验证工作负载族'),
 ('FULL_SYSTEM_EXPLORATORY_TIMING_EXECUTION','GO','完成六个代表批次，均为探索性条件结果'),
 ('CONDITIONAL_TIMING_BASE_FREEZE','CONDITIONAL_GO','须锁定假设、适用范围和误差口径后由研究者决定'),
 ('FORMAL_PERFORMANCE_READINESS','NO_GO','GPU 缺测、链路与外围端口未标定，缺少真实数值及系统外部验证'),
 ('PIPE_EXP_IMPLEMENTATION_READINESS','NO_GO','未验证重叠、争用和队列行为，未授权启动')]
 save('integration_readiness_v3.json',dict(frozen=False,review='PENDING',decisions=[dict(item=k,decision=v,basis=b) for k,v,b in grades]))
 for name,i in [('functional',5),('conditional_timing',8),('formal_performance',9)]:
  k,v,b=grades[i];save(name+'_freeze_readiness_v3.json' if i!=9 else 'formal_performance_readiness_v3.json',dict(item=k,decision=v,reason=b,automatic_freeze=False,scope='run03 candidate only',gates={u:w for u,w,_ in grades}))
 gaps=[
 ('研究者审批','PENDING','冻结','功能、条件时序分别签认，保留版本与适用范围','integration_readiness_v3.json'),
 ('端点时钟与面积','ASSUMPTION','物理签核','验证 1RW 宏、控制器门数、CDC、布线与 PVT','endpoint_incremental_area_model.csv'),
 ('七类 GPU 算子','UNMEASURED','正式计时','按独立清单测 1304 个形状，另验留出点和实际布局','targeted_gpu_calibration_manifest.csv'),
 ('原 GPU 插值','LIMITED','正式精度','补独立样本并审查偏差，禁止用目标点自证精度','gpu_latency_resolution_report.csv'),
 ('通信与回执','SENSITIVITY_ONLY','正式计时','测路径 B/C/D/E、握手、DMA、同步和并发带宽','communication_scenarios.yaml'),
 ('数值与稳态','NOT_RUN','正式性能','用小样本核验真实 PU 数值，独立重复 GPU-only','targeted_gpu_calibration_scripts/README.md'),
 ('原生整批','NOT_RUN','全局精度','按需原生核验更长组合，记录开放行和刷新偏差','state_aware_independent_validation.csv'),
 ('共享资源重叠','UNSUPPORTED','PIPE-EXP','先用原生模式验证跨资源并发、队列和多信用','resource_timing_validation.csv'),
 ('其他 54 批','NOT_RUN','扩大覆盖','仅在后续获准后按真实轨迹逐批执行','timing_batch_scope.csv')]
 write('remaining_gaps_v3.csv',[dict(gap=g,status=s,impact=i,resolution=r,evidence=e) for g,s,i,r,e in gaps])
 matched=data('matched_wall');cost=data('local_simulation_cost')
 (Q/'system_simulation_cost_report.md').write_text(f"""# 模拟器宿主成本

下表为本机单进程墙钟秒。原生计时包括 Python、六域初始化和记录，其中 L1 的主探针含落盘，L2 同样本复测不含末次校验与落盘。运行期间有其他本地任务，用于评估可执行性，不能作为固定加速比。

{mdtable(['K1 同输入','任务','L1 秒','L2 秒'],[(x['kind'],x['matched_tasks'],num(x['L1_s']),num(x['L2_s'])) for x in matched])}

L3 只读探针输入并执行状态计算、EventEngine 和误差检查，不生成逐命令日志。下表为同一序列的原生快速路径与 L3。计时边界不同，禁止转换为硬件性能比。

{mdtable(['序列','任务','L2 秒','L3 秒'],[(x['source'],x['tasks'],num(x['native_s']),format(float(x['L3_with_checks_s']),'.6f')) for x in cost])}

完整条件时序包含图序列读取、实际事件、资源账本验证和压缩区间写盘。独立的功能 Trace 生成、模型校准与重复运行另计。

{mdtable(['批次','事件','时序墙钟秒'],[(x['batch'],x['events'],num(x['wall_s'])) for x in wall])}

六批主场景合计 {sum(float(x['wall_s']) for x in wall):.3f} 秒。L2 仍逐行执行 294912 个权重请求，且需逐域推进 GPU 间隔。K1 有 5280 个冷行，另有 3072 个页和 720 个 Decode Context。因此完整时序采用已通过串行留出验证的 L3。没有用局部用时放大得到任何整批时延。
""")
 metrics=mdtable(['批次','B×输入','TTFT ms','TPOT ms','端到端 ms','输出 token/s'],[(x['batch'],f"{y['requests']}×{l}",*[num(x[k]) for k in ['TTFT_ms','TPOT_ms','E2E_ms','generated_tokens_s']]) for x,y,l in zip(results,res,[512,2048]*3)])
 components=mdtable(['批次','GPU','ATT 含写页','EXP','外部通信','端点独占','对齐'],[(x['batch'],*[num(x[k]) for k in ('GPU_ms','ATT_incl_page_ms','EXP_ms','communication_ms','endpoint_exclusive_ms','alignment_ms')]) for x in results])
 src=mdtable(['批次','实测查表 ms','插值 ms','探索 GPU ms','冷行','信用占用 ms'],[(x['batch'],*[num(int(x[k])/1e9) for k in ('EXACT_LOOKUP','INTERPOLATED','SCAN')],x['EXP_count'],num(int(x['credit_hold'])/1e9)) for x in res])
 cap=mdtable(['情景','类型','端点增量占 Die','总占 Die','可用行/Bank','可分配 B/Bank'],[(x['scenario'],x['kind'],format(float(y['increment']),'.4%'),format(float(y['total_fraction']),'.4%'),x['rows'],f"{int(x['bank_usable_B']):,}") for x,y in zip(data('updated_dram_capacity_model'),data('updated_die_area_budget')) if x['kind']!='Normal'])
 accuracy=mdtable(['本地服务','样本','均值 %','P95 %','最大 %'],[(k,v['abs_pct']['n'],*[num(v['abs_pct'][i]) for i in ['mean','p95','maximum']]) for k,v in fit['stats'].items()])
 report=f"""# SYS-EXP-00C run03 验收报告

**2026 年 12 月 29 日 · 独立候选 · 等待研究者审核**

六栈候选已完成有界端点功能验证和六个代表批次的条件计时。功能基线与条件时序基线可分别提交审核。**没有自动冻结。正式性能评估与 PIPE-EXP 均为 NO_GO。**

## 1　分级准入

{mdtable(['验收项','结论','依据与边界'],grades)}

本报告中物理闭合指架构模型的地址、容量、端口、生命周期和信用可完整记账。实际 SRAM 宏、供电、时钟、线路及版图均未签核。Architecture B、六栈 4∶2∶2、Qwen3-30B-A3B、每层 96 Hot / 32 Cold、E3、ATT-EXP-06 / Layout D / Extended-M6、Balanced G4 / Layout B / L32 和原 Gate/Up/Down 保持。GPU 为 A100-SXM4-80GB Mode A。

## 2　端点改变与证据

每类各 96 个端点，均在 PIM Die 的 Slice 外围。EXP 每片 4 KiB 输入、8 KiB 输出，ATT 每片收发各 16 KiB，各另备 4 KiB 控制。控制实际分配 1728 B，保留 2368 B。总新增 4.875 MiB。单信用保持至末端确认。原 BG 分区、Gather、I0 与输出槽没有挪用。[架构和所有权](pim_endpoint_architecture.md)与[逐片资源清单](pim_endpoint_resource_manifest.json)记录地址、宽度、方向和回调。

|原生首任务|原回调旁路|正常候选|慢消费者|慢消费者相对正常|
|---|---:|---:|---:|---:|
|EXP 单行|386.219 µs|386.235 µs|386.491 µs|+0.256 µs|
|ATT 513 位置|273.852 µs|273.898 µs|278.608 µs|+4.710 µs|

以上是同一输入就绪时刻到本地完成，外部传输、RX 读取与对齐另计。未包装的原回调和零开销旁路逐项一致。候选只推迟生产者释放，正常端口也会改变完成时间。慢消费者每段额外延迟 256 周期，ATT 最多占两个接收位置。原生证据见 [EXP](exp_endpoint_timing_tests.json)、[ATT](att_endpoint_timing_tests.json) 和 [仲裁复核](port_regression.json)。首次 EXP 检查漏计两个预置 Bank 状态的独立探针，已改按完整事件集校验并复跑，原记录保留在 diagnostic_seed_event_error.log。

- EXP 逐行验证 1、46、2226、2903 行。最大组来自 K6-02 第 10 层专家 50，独立逐字节实验覆盖全组。K6-00 第 31 层专家 26 为 2226 行。长组结果是协议与容量证据。没有重跑 run02 的旧长组原生计时。
- ATT 在 K1、K3、K5、K6 验证同片 1、2、4、4 Context，短长连续序列均覆盖第 15 步。只向当前 Context 交付 QKV。每个工作 Bank 峰值 2048 B，低于 4096 B 查询 RF。原生记录检查每次追加 32 条 K RAW、1024 B V 旁路和排空。CPU 合成 GQA 的 32、33、513、2063 位置对照见 [数值测试](synthetic_gqa.json)。
- 六批按真实路由、索引与路由权重位模式执行所有图节点。逐片标签覆盖 {fun['fragments']:,} 个 512 B 负载，消息与 ACK 各 {fun['messages']:,}，共 {fun['grants']:,} 次端点授权与归还。{fun['nodes']:,} 个节点完成，{fun['scattered']:,} 个 Top-8 槽归位，其中 {fun['cold']:,} 个冷行。1248 个 KV Context 最终全部释放。片数因候选改用 512 B 统一负载而变化。全批没有执行真实权重数值推理。

## 3　容量与部署

沿用 00B-1B 三档密度、SRAM 占用率和门等效模型。新增端口按 SRAM 面积 30% / 20% / 10%，控制按每片 64000 / 32000 / 16000 NAND2 等效，布线再按增量小计 30% / 20% / 10%。这是本轮自定的敏感性假设。把原面积与增量合并，按每 Die 的等效字节密度换算，向上取整扣除整行，按 16 KiB 对齐并保留每 Bank 一页。

{cap}

每个 EXP Bank 的专家分片 2359296 B，三档均可放 6 槽。复核 1536 个冷专家、18432 个矩阵地址段、9984 个 KV 范围、8364 个 Normal 段。静态与运行时各审查 221184 条 Bank 记录，原地址变化为零。Normal 每 Bank 可分配 16760832 B。为位置编码与派发临时量另留 Normal 页，K6 Prefill 原有 1730101248 B 余量降至 1713307648 B，额外压力 1168588800 B 后全局余 544718848 B。压力值仅为总量敏感性。详细分配见 [容量表](endpoint_capacity_scenarios.csv) 的 adjusted_free_B 和 [新增 Normal 地址](gpu_scratch_binding_v3.csv)。

## 4　三级模拟与独立验证

L1 和 L2 在本轮 74 个同输入局部事务和输出 ACK 上一致，未据此推断整批等价。L3 用 K1-00、K2-00 的 339 个事务拟合。留出批次包括 K3-00、K5-00、K6-00 及追加的 K3-01、K4-00、K5-01、K3-02。测试覆盖 ECG 位置、物理行命中与冲突、刷新相位、连续任务、不同链路与慢消费者。原生训练与验证文件分离。工程准入目标为平均不超过 5%、P95 不超过 10%。

{accuracy}

含端点和通信的事务误差均值 1.238%、P95 2.356%。连续序列累计时刻误差均值 0.175%、P95 0.462%、最大 1.031%，串行顺序相同。独立验证按绝对差之和计，命令忙碌误差 1.498%，本地忙碌误差 0%，刷新次数误差 5.351%。基线路径的通信队列等待均为 0，绝对差 0，不能据此判断拥塞精度。85 行 EXP、48 次 ATT 和大量页写入不足以确定完整系统预测精度。详见 [状态模型](state_aware_system_model_spec.md)、[留出事务](state_aware_independent_validation.csv)、[序列误差](sequential_error_validation.csv) 和 [宿主成本](system_simulation_cost_report.md)。

## 5　完整条件计时

**EXPLORATORY_CONDITIONAL_MODEL_RESULT** 适用于下列全部表格和扫描。Level A 的 K1 第 0 层 Prefill 为 205.816 ms，第一次 Decode 为 3.278 ms，不含模型首尾层外算子。随后执行 K1-00，再逐批执行 K2-00 至 K6-00。每批从头执行 48 层 Prefill、15 步各 48 层 Decode 和采样，另 54 批登记为 NOT_RUN。严格阻塞，无跨请求流水。TTFT 含首次采样，TPOT 取随后 15 步平均，吞吐为 B×16 除以端到端秒数。

{metrics}

### 互斥耗时分解（ms）

{components}

每项只入总账一次。ATT 含 KV 页写入和追加。端点独占包括片段服务和 RX 至原入口的读取。原生产者的 TX 等待已在核心服务中。信用占用与通信、本地计算重叠，不能再相加。严格阻塞时没有已发任务排队，待发任务由前驱约束。峰值与逐步结果见 [资源表](baseline_resource_statistics_v3.csv) 和 [逐步时延](baseline_timing_results_v3.csv)。

### 时间来源

{src}

GPU 查表来自导入的 v2 记录。插值与缺测项独立标记。全 60 批清单有 1809678 次查表、314871 次插值，另有 1304 键共 253016 次调用未测。探索公式按假设启动数、逻辑读写量和额外非线性处理成本计价。索引与位置生成分别单列正成本。主场景取 10 µs、200 GB/s 和约 10.403 GB/s B3，仅为网格中点。L3 的 PIM 参数来自原生局部模拟，完整批次没有混入逐命令实测段。GPU 内部访存与 PIM Bank 的精确竞争不在 Mode A 范围。

K1 对 GPU 的 3×3 网格逐点重跑，固定中间链路时端到端为 4034.197–4590.761 ms。固定 GPU 中点时，三档链路由慢至快为 4141.750、4127.012、4118.759 ms。两组共享中心，共 11 个不同组合。它们不构成可信上下界，也不代表预测精度。[扫描明细](K1_exploratory_sensitivity.csv)与[逐键来源](gpu_missing_shape_parameter_mapping.csv)可复查。K6 的 356390 个冷行贡献 138239.879 ms，说明该条件下主要耗时集中在严格串行冷行路径。这里没有计算论文加速比。

## 6　回归、复现与补测

[事件复核](independent_ledger_validation.json)逐条重读 {tim['totals']['events']:,} 个计时事件。两次独立执行匹配 {det['files']} 份确定性产物，JSON 规范化后比较，墙钟记录除外。历史两轮各 230 项由原回归和哈希证据继承。原仓库 10053 个文件和额外 14533 个保护条目的前后摘要一致。未改变历史提交、已有未跟踪目录或冻结状态。

在本目录运行 `bash reproduce.sh --verify` 校验交付。运行 `bash reproduce.sh` 将使用既有本地原生依赖、原数据和打包源码在同级新目录复现，不覆盖本次结果。脚本无需 GPU。[补测包](targeted_gpu_calibration_scripts/README.md)已对全部 1304 个键和 7 个新留出点执行 CPU 布局与精度检查，核对六批 26 个请求的清单。CUDA、稳态 GPU-only 和真实张量采样脚本未上机执行。

## 7　待研究者集中决定

1. **功能候选**。建议接受单信用、4.875 MiB 外围 SRAM、512 B 片和按需交付作为功能版本审核对象。三档均维持 6 槽，六批归还全部信用。若要求电路级证明，先完成端口宏与时钟域验证。
2. **条件时序**。建议将 L3 限定在相同形状、严格阻塞、每次排空的复现实验。优先核验 GPU 七类操作、DMA 回执和三档链路，再讨论正式模型。不得把中点升格为标定值。
3. **后续范围**。可复用事件接口、端点状态机、地址映射和原生对照夹具。并发、队列、开放行精度及跨请求重叠需要新的独立证据。建议保留 PIPE-EXP 禁入状态，待单独授权。详见 [剩余缺口](remaining_gaps_v3.csv)。

本轮至此停止，等待审核。
"""
 (Q/'SYS-EXP-00C_run03_report.md').write_text(report)
if __name__=='__main__':main()
