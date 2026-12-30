from validate import *
def doc(file,title,body):
    (D/(file+'.md')).write_text('# '+title+'\n\n'+body.strip()+'\n')
def grid(file,header,body):
    keys=header.split()
    table(file+'.csv',[dict(zip(keys,row.split('|'),strict=True)) for row in body.strip().splitlines()])
def design():
    grid('architecture_comparison','dimension A_LLMSimulator B_SYS_EXP C_AttAcc source','''
代码复用|复用模型图和调度|复用 EventEngine 与适配器|复用 Transformer 和 PIM 包装|module/decoder.cpp, framework.py, system.py
Qwen3 MoE|缺目标配置与语义|已有目标配置和门控校验，缺全图|短序列 dense 模型|model_config.h, router_format_check.json, src/model.py
MHA GQA MQA|按头比计算，MQA 未回归|原 PU 三类实测|配置有分组字段，未证三类|attention_gen_impl.cpp, attention_supply_tests.csv
真实路由|Sum Gen 双专家读入|可接外部逐行 Top8|缺逐 token 路由|scheduler.cpp, validate.py
ATT PU|替换 attention handler|Probe 接入 Run|替换 score 计时|executor.cpp, attention.py, devices.py
EXP PU|拆分 expert.cpp 和派发|Die 回调保留 ECG|新增 MoE 图|module/expert.cpp, prototype.py
DRAM 时序|需切换私有分支|直接驱动 HBM3-PIM|原生子进程|dram_interface.cpp, driver.cpp, ramulator_wrapper.py
时间轴|device_time 需重接|精确 ps 屏障|汇总层耗时|cluster.cpp, prototype.py, system.py
共享资源|局部设备统计|可配置逻辑锁|Trace 内共享|hardware/device.cpp, persist.py, PIM_DRAM_system.cpp
动态请求|需跨模块桥接|按需 send|先生成再执行|dram_request.cpp, contracts.py, ramulator_wrapper.py
反压|需回调至模块|实测拒绝与重试|仅子任务内可见|hbm_requests.csv
去重|需拆 inclusive GPU|每任务唯一账本|须删除原 score 计时|linear_impl.cpp, contracts.py, devices.py
扩展调度|已有策略与本题冲突|可扩展依赖，未启用|需重构汇总|scheduler.cpp, framework.py, system.py
复现|原示例保留|两者隔离保留|原示例保留|logs/
修改范围|图、路由、时钟、DRAM|独立接口与诊断副本|模型图、事件、调用边界|prototype.py, orig/exp_instrument.patch
维护|维护第二种 ABI|保留单一选定实现与适配器|保留离线缓存与新事件层|simulator_version_manifest.json
可信范围|原示例|合成控制流和局部时序|原示例|experiment_status.csv''')
    grid('dram_backend_comparison','feature stock_b7c7027 AttAcc_patch requested evidence','''
HBM3|无 rank，2Gbps 预设|新增 rank 和 5.2Gbps|核验组织与刷新|src/dram/impl/HBM3*.cpp
PIM Command|无本分支扩展|MACAB SB PB 等|保留原基线|base/request.h
PIM Controller|Generic|独立队列和 PIM 调度|需内部事件|hbm3_pim_controller.cpp
Bank timing|IDRAM 就绪检查|同接口且有 HBM3 刷新|复用|ecg.cpp
Callback|原生读|原生读，写和 PIM 无等价回调|扩展写和内部提交|driver.cpp
Heterogeneous Die|无|无三类归属|需逻辑到物理绑定|hbm3_pim_linear_mappers.cpp
ATT PU|无|无候选原生实现|外接 Run|attention.py
EXP PU|无|无候选原生实现|外接 Die|experts.py
共享|每通道控制器|通道内普通与 PIM 队列|缺跨 Die TSV|PIM_DRAM_system.cpp''')
    (D/'attacc_backend_comparison.csv').write_bytes((D/'dram_backend_comparison.csv').read_bytes())
    dump('selected_architecture.json',dict(status='selected_for_integration',design='B',engine='SYS-EXP EventEngine',timing='AttAcc HBM3-PIM, b7c7027 + orig/ramulator.patch',
        attention='ATT-06 Run + Extended-M6',expert='Phase B Balanced G4 Layout B L32 E3',GPU='MOCK_GPU, LLMSimulator formulas as uncalibrated reference',
        original_attacc='offline baseline',original_ramulator='DDR4 control only',physical_approval=False,shared_instance=False))
    doc('architecture_candidates','候选路径','''A 由 LLMSimulator 模块图决定算子顺序，需将执行表及设备计时改成可挂起的外部请求。B 将原两种 PU 作为 SYS-EXP 任务，复用已有事件账本，使用动态存储请求。C 从 AttAcc 的层级循环扩展 MoE、外部路由和在线时钟。

完整的 17 项逐维比较见 [比较表](architecture_comparison.csv)。采用能运行现有 PU、能截住输入返回、保留历史结果三项优先条件，没有用任意数值评分。''')
    doc('selected_cosimulation_architecture','B 方案与执行边界','''控制面采用 SYS-EXP 的 EventEngine、GPUAdapter、MemoryAdapter 和严格的逐层阻塞。唯一选用的底层时序实现为 AttAcc 修改版 Ramulator2 HBM3-PIM。原版仅用于 DDR4 对照。原 AttAcc 的系统和 Trace 是隔离基线。LLMSimulator 仅为后续标定的算子形状和公式来源，运行中 GPU 明确为 MOCK_GPU。

计算由原 ATT-06 的 Run 和 Phase B 的 Die 承担。Normal 与 ATT 各有一个常驻控制器进程，EXP 有一个常驻本地 IDRAM。此处统一的是后端代码与时间单位，三个实例没有共享物理队列。禁止叠加三个域的带宽。[结构图](figures/figure_02.pdf)''')
    doc('architecture_decision_record','决策记录 B0','''决定保留 SYS-EXP。A 的设备内部推进与 GPU 访存计费需要拆分，C 的缓存式子进程不能响应 PU 动态需求。B 的 G03 和 G05 已直接运行并能以任务回调阻塞下一段，因此接入代价较低。代价是后续必须做共享仲裁、真实写完成和 GPU 标定。

确定 HBM3-PIM 的依据为实测读返回、队列拒绝、原 ECG 已调用其 IDRAM，以及原分支具有可复现的 PIM 命令基线。若统一控制器无法承载本地通路，应重新评估对原版的扩展。严禁两套控制器对同一访问计时。''')
def interfaces():
    grid('interface_compatibility_matrix','backend ingress completion boundary source','''
Normal|MemoryRequest|原生读回调|写仅突发结束|contracts.py
ATT|Memory.submit 按窗口|原生读再经 S0|独立列时序代理|attention.py
EXP|stream_start_tagged|arrive 与 MAC mask|独立 IDRAM，统一记录为事后核验|experts.py
原 AttAcc|Trace|命令排空|离线|src/main.cpp
LLMSimulator|C++ 设备表|device_time|无本系统原生回调|src/hardware/executor.cpp
GPU|Mock 指令|屏障|未标定|prototype.py''')
    doc('cosimulation_interface_spec','在线接口契约','''见 [SystemTask](system_task_schema.json) 和 [MemoryRequest](memory_request_schema.json)，实现为 contracts.py。时间均为整数 ps。任务依赖必须已存在，按完成时间和资源释放时间的最大值启动，运行记录保留输入输出对象。GPU 张量仅为控制流对象，传输 shape 表示字节向量。请求 ID 在运行与域内唯一，父任务须先登记，地址先检查路由、范围、对齐和译码。生产者与消费者使用绝对时刻。

Backend.can_accept_request 是入口容量及到时检查，底层 submit_request 返回值才是最终接收结果。拒绝时不改变 ID，逐 tick 重试。advance_time 推进所有必要时钟边沿，poll_completed_requests 返回请求及实际读回调时间，get_resource_statistics 导出统计。无物理路线的 PIM 输入输出类型只保留分类，真实提交直接拒绝。EXP 目前以 tagged fragment 接入，统一记录仅在捕获后校验。''')
    doc('backend_callback_spec','请求与完成状态机','''生成 → 等待父任务及到达边沿 → 接收或重试 → 命令 → 读回调或派生写突发末尾 → 本地供数 → 可消费。C++ driver.cpp 在插件位置观察发令，取实际 mem.tick 次数，避开双发插件调用次数。记录 R 为原生 callback，depart 为预计返回，实际回调可以更晚。W 在 WR 加 nCWL 加 nBL 后报告，未覆盖写恢复或持久化，不能用于物理写确认。PIM 命令发射不代表结果就绪。

重复 ID、提前提交、地址或域错误、时钟回退拒绝，超时抛错。C03 重试使用同一 ID，正常请求全部排空。logs/invalid.json 专项销毁前保留 1 个未完成请求并显式记录。''')
    doc('pim_execution_interface','PU 调用边界','''ATT 由 InitializeAttDRAM 分配原 Extended-M6 页，Probe 替换供数入口，再调用 Run(fast=False)。原 Engine.enqueue、deliver 和 Phase.issue 管理依赖、latch、VTB、MAC、共享 Softmax、R0 及 SRNU。AppendKV 更新 K 与 VTB，原型以可见性为界，未模拟完整 KV 释放生命周期。Legacy 另测 16 步及释放。

EXP 使用 fixture 和原 Die，保留 G4、B、L32、E3、队列、Worker、SiLU 及 MAC。调用方只重置初始合成到达列表，按前序事件释放任务，经 records.append 回送完成。不在任务间关闭 stream。专家事件带 task、token、expert、ECG、物理 Bank 与矩阵标识。缺统一内部 request port、外部 credit 和跨域写确认。''')
    doc('global_clock_model','混合时钟推进','''逐周期可保留刷新但全图开销大。纯事件法及直接跳下一事件会遗漏 DRAM 内部推进。选混合方案，SYS-EXP 用 Fraction 精确维护 ns，输入输出为整数 ps。Normal 和 ATT 子进程逐 tick，EXP 原 stream 在 stop 前运行到首个 MAC 完成或事件。仅活动域推进到所需边沿，闲置域下次调用补 tick。各实例不做跨域并发冲突推断。

N 个周期对应 N × period_ps，消费边沿向上取整，误差小于一个消费周期。ATT 2000 ps 来自 config，EXP 1000 ps 来自 PARAM，HBM 769 ps 来自 IDRAM，DDR4 对照为 833 ps。GPU 只有 Mock 事件，没有假设器件频率。参见 [转换测试](clock_conversion_tests.json)。''')
    doc('event_synchronization_spec','同步与持久性','''G03 与 G05 每个任务只有上一个已完成任务作为前驱。Normal 读的实际回调解除 QKV 屏障。ATT 的局部窗口允许先预约，再把未来时刻交给原 PU，计算受数据时间约束。EXP 完成触发有限带宽回传，Combine 完成后才可启动下一层。事件检查涵盖父边、资源互斥、无环、连续起止、最终账本与事件数。

C07 在第一请求未返回时提交第二任务，两读共用一次 ACT，跨刷新后重新 ACT。G05 跨层保留 Normal、ATT 控制器及 EXP Die，局部地址复用同一逻辑夹具，未验证不同真实层的联合驻留。不同域不共享刷新或 Bank 状态。''')
    grid('latency_ownership_matrix','category GPU PU DRAM System owner_or_rule','''
Pure Compute GPU|候选算子|无|无|Mock 占位|正式关闭
Pure Compute PU|无|MAC Softmax SiLU|无|仅等完成|原运行器
Local Memory Access|无|S0 或 L32|仅底层时序|无|本地搬运与命令分段
Data Supply Stall|无|观察|产生到达|不累加|依赖边
Buffer Stall|无|信用与队列|无|不累加|PU
Resource Queue Time|无|本地仲裁|控制器队列|任务资源|按资源分别归属
External Communication|无|无|无|MOCK_LINK|物理路径禁用
Command Time|无|无|命令签发|不累加|IDRAM
Synchronization Time|无|本地屏障|无|链路同步与前驱|各自独立边界
Kernel Launch Time|缺标定|无|无|不建模|BLOCKED
DRAM Timing|无|无|IDRAM|仅等待|同访问唯一''')
    grid('memory_accounting_matrix','access execution external_charge status','''
Normal GPU RD|send + callback|普通读一次|测试可用
GPU WR|WR+nCWL+nBL|仅突发一次|物理完成缺失
ATT KV|隔离代理加 S0|不占 GPU|仅局部诊断
EXP 权重|ACT PRE REF 加 L32|不占 GPU|仅局部诊断
输入输出|Mock 链路|按字节一次|物理缺失
GPU inclusive|算子内 max|禁止追加同一访问|未接入
原 AttAcc|score 内部聚合|不加入新原型|基线''')
    doc('double_counting_audit','计费专项核验','''禁止原 ATT 总时长再加 Ramulator KV 时间、原 EXP 总时长再加权重读取、LLMSimulator 总时长再加 GPU memory。三种重复声明由 Ledger.book 的同任务同项目检查拒绝。G 原型只提交各 PU 的包含等待的完成区间，DRAM 回调进入计算因果链。同步和外部搬运只在 Mock 路径记一次。没有相减重构。

队列、数据等待、局部 busy 是跨 Bank 累计量，不能相加得到墙钟跨度。账本无法识别两个不同 ID 指向同一物理数据的别名，正式放行仍需统一地址及流量归属。''')
    doc('legacy_vs_coupled_mode','两种模式','''Legacy 调用未改动的 API，结果见 regression_results.json。局部在线诊断中，ATT 替换原 DRAM.submit，按有限窗口等待独立控制器返回并通过 S0。GQA 27202 到 34583 周期的差异包含窗口排空、原生调度、刷新及对齐变化，不能全部归因于物理访存。EXP 原生 L32 路径本已调用 IDRAM，无第二次权重回放。零注入副本与原件逐记录一致。

全系统 Coupled Mode 为 BLOCKED。原 AttAcc 为 OFFLINE_TRACE_INTEGRATION。系统原型含局部在线回调，尚未达到全局 CLOSED_LOOP_COSIMULATION。''')
    doc('bank_pu_supply_interface','Bank 到 PU 的供数','''ATT 原始 32 B 请求依 placement 定位，按原 Transfer quantum 分批，入口上限 16。独立 HBM3-PIM 控制器的 RD 回调给出列访问代理时间，S0 以 16 B/PU 周期串行交付。整窗口排空再填充是保守接口限制。该代理包含普通 CAS 的约束，物理内部路径仍须单独验证，不与 GPU 数据总线合并。见 attention_dependency_checks.json 和 k4_reference 三类 jsonl。

EXP 通过 ecg.cpp 的 get_preq_command、check_ready、issue_command 管理开行与刷新，等 readyAt，再受 BG 预算和 FIFO 约束本地供给。ecg_stream.h 中 due 到达后才 arrive，consume 断言已到。32 B 片段可提供 16 个 FP16 元素，不等于每周期 32 个 lane 一定填满。exp_events 逐请求和 MAC 记录交叉核验。延迟副本仅修改返回注入并提高日志上限，见 orig/exp_instrument.patch。

五类人工供数使用独立有限信用消费者，见 backpressure_validation.json。原 ATT 也实测这五种情形，固定增加 9 拍，间歇每五请求增加 12 拍，拥塞和反压分别限制测试入口为 2 和 1，未更改 PU 缓冲容量。EXP 另测固定 9 拍与原生 FIFO 等待。人工延迟不参与 G 原型。''')
    dump('heterogeneous_die_interface.json',dict(fields='stack_id die_id die_type channel_id pseudo_channel_id bank_group_id bank_id pu_id resource_group_id'.split(),die_types=devices[1:],
        logical_fixture=dict(stack_id=0,die_id='type namespace',pu_id='ATT local bank / EXP ECG + bank',resource_group_id='logical lock key'),
        physical_binding=None,scope='test only'))
    dump('logical_address_mapping.json',dict(scope='logical test namespaces, not physical capacities',source='HBM3-PIM mapper + actual placements',
       spaces={NORMAL:'[0, 2^34) test decode range',ATT:'[0, 2^28) restricted to allocated extents in logs/k4_reference*.json',EXP:'[0, 2^28) resident E3 bases in exp_events/map.json'},
       bits='ch33:30 pch29 rank28 bg27:26 bank25:24 row23:10 col9:5 byte4:0',buffers='task_id/out, previous task object, no physical address',alignment=32))
    grid('die_access_permission_matrix','requester normal ATT EXP evidence','''
GPU|RD/WR|禁止直达，Mock 对象传送|禁止直达，Mock 对象传送|logs/invalid.json
ATT|拒绝|KV 已分配页|拒绝|attention.py
EXP|拒绝|拒绝|E3 已驻留权重|exp_events/verified.json''')
    doc('shared_resource_interface','逻辑资源接口','''每次任务传入有序资源 ID 集合，资源组使用相同键即互斥。persist.py 对 Channel、Controller、CommandBus、DataBus、TSV、Bank 各提交两个独立任务，以实测读时间作测试占用窗口并检查第二任务排队。该窗口仅检查排他逻辑，不代表各总线实际占用时长。

G 中共享 Mock 路径使用同一组 controller、TSV、IO、command、staging。没有真实的 TSV 路由、命令/数据冲突矩阵和三域共用控制器，不能将三个实例各自的峰值带宽相加。''')
if __name__=='__main__':design();interfaces()
