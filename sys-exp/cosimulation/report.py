from design import *
def protection():
    base=D/'before';now=D/'after'
    stats={p.name:dict(before=sha(p),after=sha(now/p.name),lines=len(p.read_bytes().splitlines())) for p in base.iterdir()}
    assert all(v['before']==v['after'] for v in stats.values())
    dump('source_protection_manifest.json',dict(files=stats,root=str(Path.cwd()),details='before/ and after/ SHA256 lists',
       files_sha256='research root including third_party and historical results, except .git, .venv, pycache and sys-exp',
       sys_sha256='sys-exp except new cosimulation and SYS-EXP-00B-0',third_party_sha256=os.environ['V'],src_sha256=os.environ['W'],
       status='PASS',scope='regular files. No claims about timestamps or ignored environment metadata'))
    dump('protection_check.json',dict(status='PASS',head=(base/'head').read_text().strip(),git_status_unchanged=True,
          original_untracked=(base/'status').read_text().splitlines(),diff_unchanged=True,unchanged_digests=sum(x['lines'] for k,x in stats.items() if k.endswith('.sha256')),
          approval_changed=False,source='source_protection_manifest.json'))
    dump('experiment_manifest.json',dict(batch=D.name,task='SYS-EXP-00B-0',workspace=str(Path.cwd()),prior=str(U),
        artifacts='artifact_checksums.sha256',source='source.sha256 and source/',command='bash reproduce.sh',version='simulator_version_manifest.json',
        experiments='experiment_status.csv',scope='simulation diagnostics only',chronology='protection, inventory, original, design, contracts, diagnostics, ATT, EXP, persistence, blocking prototype, regression, figures, verification, report',
        host_measurements='cosimulation_results.csv host_wall_s measures Chain construction through drain. Peak RSS is cumulative per process/child high-water mark. output_B is case log. No hardware speedup.',
        output_bytes_before_packaging=sum(p.stat().st_size for p in D.rglob('*') if p.is_file() and p.name!='artifact_checksums.sha256'),
        caveats=['standalone tests and fixtures','mock GPU and links','independent native state domains','write burst boundary only']))
def acceptance():
    items='Ramulator2版本 AttAcc版本 LLMSimulator版本 原始小例复现 源码差异 引擎选定 DRAM实现选定 分工 ATT及EXP接口 MemoryRequest 请求通知 请求反压 多时钟转换 全局时间 DRAM持续状态 ATT供数 EXP供数 PU等待 内外访存区分 时间去重 异构逻辑接口 最小原型 原PU未修改 确定性回归 无额外优化 可追溯复现'.split()
    evidence=('simulator_version_manifest.json '*3+'simulator_reproduction_results.csv orig/ramulator.patch selected_architecture.json dram_backend_comparison.csv architecture_decision_record.md pim_execution_interface.md memory_request_schema.json backend_callback_spec.md hbm_requests.csv clock_conversion_tests.json cosimulation_event_trace.jsonl persistent_state_tests.json attention_supply_tests.csv expert_supply_tests.csv data_supply_trace.jsonl memory_accounting_matrix.csv latency_accounting_tests.json heterogeneous_resource_tests.json cosimulation_results.csv protection_check.json regression_results.json source.sha256 reproduce.sh').split()
    cond={11:'原生读通过，写及 PIM 结果确认未齐',14:'串行控制流通过，跨域共享时序未证',15:'各域保持，三者非同实例',16:'隔离 CAS 与 S0',17:'原 IDRAM 与 L32 局部通路',18:'两类局部模型',19:'区分逻辑账目，未校准实物',20:'覆盖已测 ID，物理别名和 GPU 拆分未验证',22:'仅 Mock 阻塞控制流'}
    table('acceptance.csv',[dict(id=i,item=k,status='PARTIAL' if i in cond else 'PASS',boundary=cond.get(i,'B0 only'),evidence=e) for i,(k,e) in enumerate(zip(items,evidence,strict=True),1)])
def report():
    g=read('integration_readiness.json')['gates']
    gate_table='\n'.join('|'+r['item']+'|'+r['status']+'|'+r['scope']+'|' for r in g)
    s=next(r for r in rows('cosimulation_results.csv') if r['case']=='G03')
    a=rows('attention_supply_tests.csv'); exp=rows('expert_supply_tests.csv')
    assert [int(x['cycles']) for x in a]==[251675,34583,38591,45011,47159,50023,86442,36531]
    assert [int(x['cycles']) for x in exp]==[159739,319603,339780,159739,196310]
    assert len(rows('experiment_status.csv'))>=59
    dev='联调时修复了 Mock 链路浮点累积、ECG 到达参数和部分事件字段可选的问题。原失败日志保留在 logs/attempt*。' if (D/'logs/attempt1_float.log').exists() else '本批为独立复跑，开发记录保存在 run01。'
    doc('SYS-EXP-00B-0_report','SYS-EXP-00B-0 联合模拟架构与集成可行性验证',f'''
**结论为 CONDITIONAL_GO。已完整验证至 L3。** 系统选用 SYS-EXP 事件引擎，唯一选定的 DRAM 实现为 AttAcc 修改版 Ramulator2 HBM3-PIM。两个 PU 都有局部在线供数证据。三域尚未共享同一个控制器，L4 只具备局部证据，L5 和 L6 未通过。正式端到端性能模拟维持 **NO_GO**，未冻结 Hetero-PIM-Base-v1，未启动 SYS-EXP-00B-1。

[实验状态](experiment_status.csv) · [26 项验收](acceptance.csv) · [分级准入](integration_readiness.json) · [缺失参数](missing_parameters_updated.csv) · [八图总览](figures/review.png) · [复现脚本](reproduce.sh)

## 1　实验摘要

批次 {D.name} 完成 3 个原始模拟器的小例复现、接口实现、局部返回与等待诊断、严格阻塞的单层和双层控制流，以及两轮原始回归。A–G 共 59 项均在表中限定的测试范围内通过。G06、G07 是独立资源及异常检查。已知物理缺口另列 BLOCKED，不能把测试通过率当作硬件准入比例。

关键发现是供数可以影响原计算进度。对同一 GQA 任务限制测试入口至 1 项，周期由 34,583 增至 86,442，读取数保持 8,192。对 Expert 仅改变诊断返回时刻，任务由 159,739 增至 196,310 周期。两者都不构成真实硬件性能预测。

## 2　当前模拟器工程环境

[完整清单](simulator_inventory.csv) 和 [依赖、版本及摘要](simulator_version_manifest.json) 记录实际路径。以下路径相对于 /home/ubuntu22/att-exp/moe-pim-research。已先读 SYS-EXP-00/audit-01 的报告、准入与关联清单，并校验该批文件。

|对象|本机来源|本次用途|
|---|---|---|
|上游 Ramulator2|third_party/attacc_simulator/ramulator2 的 b7c7027 归档|用缓存依赖离线编译原 C++20 库|
|AttAcc|third_party/attacc_simulator，c600051|副本运行，子仓库有 32 项 src 文件差异|
|LLMSimulator|third_party/LLMSimulator，4192527|副本运行已有 build/run，内含独立 b526286 分支补丁|
|ATT、EXP|研究仓库 f0fe615 的 att_dram、expert_die_sim、expert_sim 和 ramulator_bridge|只读调用|
|SYS-EXP|../sys-exp/simulator|原事件和资源接口，新增代码在 ../sys-exp/cosimulation|

本机另有 3891e06 和 b30320b 工作树，均有本地修改。未混用其 ABI。详见 [环境审计](simulator_environment_audit.md)。

## 3　Ramulator2 源码分析

Factory 建立常驻内存实例，send 返回接收结果，外部逐 tick 推进。插件观察发令，原生读回调控制返回。上游 HBM3 有无 Rank 组织与按 Rank 刷新的兼容风险，DDR4 八测不外推到 HBM3。[源码地图](ramulator2_source_map.md) · [接口](ramulator2_interface_inventory.csv) · [HBM 边界](ramulator2_hbm_support.md)

DDR4 对照含顺序、命中、冲突、多 Bank、同通道竞争、跨通道、混读写及饱和。命中与冲突各 8 个串行读取，含冷启动的平均时延分别为 23 与 52.75 个 DRAM tick。96 个饱和读经过 389 次拒绝重试后全部完成。修改版 HBM3 的另一组 96 读重试 310 次，均已完成。拒绝次数按尝试计，不能加入逻辑请求数。未提供可靠计数的行分类、Bank 及通道精确忙时记 N/A。

[DDR4 结果](ramulator2_smoke_results.csv) · [逐请求与命令](ramulator2_request_trace.jsonl) · [HBM3 结果](hbm_requests.csv) · [图 5](figures/figure_05.pdf)

## 4　AttAcc 源码分析

原系统以分析式 GPU 和离线 PIM 子任务组合。score 触发 Trace、独立进程和缓存。以 1 头、d128、长度 128 生成 153 行，Bank 示例为 273 周期。GPT-175B、8×A100a、B1、Lin 128、Lout 2 的 gen 输出为 27.05329 ms。系统内部另一个请求为 L129、3 头、229 周期。这些均限原示例。

对同源基线做目录差分，发现 HBM3-PIM、PIM 队列、屏障、调度、命令、刷新、地址映射与排空等扩展。复用设备时序、控制器与 IDRAM。原 MAC 命令没有自研 PU 所需的逐字返回语义。[调用链](attacc_execution_flow.md) · [完整差异](attacc_ramulator_diff.md) · [命令表](attacc_pim_command_inventory.csv) · [复现](attacc_baseline_reproduction.csv)

## 5　LLMSimulator 源码分析

原配置为 DeepSeekV3、8×B100、合成 Decode、最大批 32、输入 1024、输出配置 10、5 次迭代，use_ramulator 关闭。两次运行 stdout 的 scheduler 总时间均为 48,314,094.378669 ns。导出的 [CSV](orig/data/) 有 4 行数据，保留原样。MLA 只属于此基线。目标 Qwen3 MoE 的 GQA、QK Norm、Top‑8、逐 token 加权合并和采样均未完成整体验证。

GPU 线性层等以峰值算力和流量估算并包含访存。设备内部时间及模块表没有即插即用的外部暂停协议。原 Mixtral 风格 Sum/Gen 双专家解析器无法直接证明支持目标路由。独立格式检查读取 6,144 行已有 Decode 门控，共 49,152 次选择，缺实际 Dispatch 与 Prefill。

[代码路径](llmsimulator_source_map.md) · [模型覆盖](llmsimulator_model_support.csv) · [GPU 审计](llmsimulator_gpu_model_audit.md) · [路由接口](llmsimulator_router_interface.md) · [扩展评估](llmsimulator_backend_extension.md)

## 6　联合模拟架构选型

保留 B。A 需要接管 LLMSimulator 内部时钟并拆开 GPU 总时长。C 必须把离线 score 和整段 Trace 改成动态请求，还缺 MoE 路径。B 直接复用原 EventEngine、原 ATT Run 和 EXP Die。选定的 HBM3-PIM 同时具备可观测读回调和已有 ECG 的 IDRAM 调用证据。原版作为控制组，LLMSimulator 仅供算子模型参考，原 AttAcc 仅作独立基线。不得让三套系统同时推进同一任务。

[17 维比较](architecture_comparison.csv) · [后端对比](dram_backend_comparison.csv) · [决策记录](architecture_decision_record.md) · [图 1](figures/figure_01.pdf)

![所选架构](figures/figure_02.png)

## 7　统一模拟接口

SystemTask 绑定父事件、对象和资源。MemoryRequest 检查父任务、时间、地址、对齐与逻辑 Die 权限。入口可接收并不保证底层接收。拒绝按同 ID 重试，回调只消费一次。普通访问、内部列代理、权重本地供数和有限 Mock 链路分账。真实 GPU 直达 PIM 的未知路径拒绝。EXP 原始 fragment 在日志上做统一格式校验，在线仍走原生接口。

[接口规格](cosimulation_interface_spec.md) · [完成协议](backend_callback_spec.md) · [PU 接口](pim_execution_interface.md) · [逻辑地址](logical_address_mapping.json) · [图 3](figures/figure_03.pdf)

## 8　全局时间轴与同步机制

使用整数 ps 和精确分数 ns。HBM3、ATT、EXP 的周期依次为 769、2000、1000 ps。Mock GPU 没有器件时钟。以任务边界驱动，DRAM 保留 tick，消费对齐只向未来取整。长时转换和累加检查通过。C07 两个不同任务存在同时未完成请求，一次 ACT 服务两读，刷新后需重新 ACT。G05 每域状态跨任务保留。Normal 与 ATT 为不同进程，EXP 使用单独的 IDRAM，跨域排队或刷新干扰未验证。

[时钟模型](global_clock_model.md) · [转换测试](clock_conversion_tests.json) · [持久状态](persistent_state_tests.json) · [资源约束](shared_resource_interface.md)

## 9　计算与访存计费责任

原型只计每个任务开始到完成的区间。ATT 的 DRAM 返回和 S0 已包含在 Run 内，EXP 的权重、MAC、激活及局部 Fabric 已包含在 Die 内。外部 Mock 传输从端点到端点单计。Normal 回调解除独立输入依赖，未对包含访存的 GPU 算子再次记账。Ledger 专项拒绝 ATT、EXP、GPU 三类重复声明。物理别名、真实 launch 和同步仍待验证。

[责任表](latency_ownership_matrix.csv) · [访存分账](memory_accounting_matrix.csv) · [去重检查](double_counting_audit.md) · [图 7](figures/figure_07.pdf)

## 10　Bank–PU 数据供给验证

ATT 单切片、Hq32、d128、上下文 128。保留 Extended-M6、Layout D、T 模式、VTB、Softmax 与 R0。用独立控制器的读返回替换原供数入口，经有限 S0 交付。其普通 CAS 约束和保守窗口排空会改变时序，不能代表物理内部通路。三个模式均执行 1,048,576 MAC。MHA、GQA、MQA 的窗口诊断分别为 251,675、34,583、38,591 周期。单步追加另验 1,024 B 写及 1,024 B VTB 旁路，未取得原生写完成。

|同一 GQA 输入|PU 周期|累计 memory_wait|完成请求|
|---|---:|---:|---:|
|参考|34,583|172,887|8,192|
|固定额外 9 拍|45,011|257,943|8,192|
|间歇供数|47,159|275,311|8,192|
|入口限制 2|50,023|296,642|8,192|
|入口限制 1|86,442|589,433|8,192|

Bank 0 首个 K 在 256 ns 生成，287.606 ns 读回调，291.606 ns 完成本地交付，292 ns 字就绪，386 ns 首次 QK 发射。首条 Softmax 在第 6929 拍开始，6986 拍完成。首个 V 于 15032.412 ns 回调，第 7519 拍字就绪，7520 拍 PV 发射。验证了 128 条 Softmax 依赖链和按 Bank、阶段的前缀守恒，未声称逐条 MAC 地址等价证明。

![局部供数](figures/figure_04.png)

EXP 使用 Balanced G4、Layout B、L32、E3 的 16 个驻留专家夹具。一个专家一个 Token 涉及 9 MiB、4,718,592 MAC。Gate、Up、Down 各 98,304 个 32 B 片段，首个 MAC 分别在第 282、1278、106375 拍，首条 SiLU 在第 500 拍就绪。逐片段检查未发现提前消费。分配峰值 256 B，未超 FIFO 上限。固定额外 9 拍后累计供数等待从 342,435 增至 487,779。累计等待跨 Bank，不能和总周期相加。两 Token 同专家和四专家任务分别完成 589,824、1,179,648 个请求。

[ATT 结果](attention_supply_tests.csv) · [EXP 结果](expert_supply_tests.csv) · [供数协议](bank_pu_supply_interface.md) · [EXP 核对](exp_events/verified.json) · [返回与消费记录](data_supply_trace.jsonl)

## 11　最小联合模拟原型

G03 的 11 个事件依次为普通输入读、QKV、Query 与新 KV 传输、Append 与 GQA、结果回传、O、Router、专家输入、Balanced 执行、专家回传、Combine。G05 两层共 22 个事件。G08 与 G03 的事件和局部确定性统计一致。这里采用 MOCK_GPU 与 MOCK_LINK，路由只触发一个合成专家。各层复用同一局部夹具，未验证全层权重驻留或真实数值张量跨设备流动。

G03 本批宿主耗时 {float(s['host_wall_s']):.3f} 秒，共 {int(s['requests']):,} 个局部和普通请求，约 {float(s['requests_per_host_s']):,.0f} 请求/宿主秒。速率按整段运行计，峰值 RSS 是进程高水位。各用例日志字节及事件速率见 [宿主开销表](cosimulation_results.csv)。[控制流轨迹](cosimulation_event_trace.jsonl) 的末端时间仅用于依赖检查。

## 12　原有模拟器与自研模块回归

L0 源码与接口、L1 原例、L2 离线 Trace、L3 动态事件和请求通过。ATT 回调代理与 EXP 原生本地流构成局部 L4 证据，完整 L4、L5、L6 均未通过。原始 AttAcc 是 OFFLINE_TRACE_INTEGRATION。

两轮各 15+203+12 项测试通过。Legacy 复核 6 个 ATT 头配置和 3 个 EXP 用例，周期和读取字节完全一致。16 步追加生命周期为 481,344 周期，旧 Mock 轨迹共 58,953 个事件。数值门限沿用原测试。EXP 插桩副本在零注入时与原件的确定性统计、记录和链路完全一致。{dev}

[回归详情](regression_results.json) · [适配差异](legacy_vs_coupled_mode.md) · [图 6](figures/figure_06.pdf)

## 13　当前局限与风险

上游、AttAcc 与 LLMSimulator 使用不同代码树。现有二进制与源码没有逐位构建等价证明。PIM 发令不等于计算完成，WR 加 nCWL 加 nBL 仅为派生突发末尾。ATT 独立代理仍含普通 CAS 约束，EXP 依赖本地流与独立刷新。共享总线只验证了互斥表达。缺统一物理拓扑、内部口、GPU、链路和真实 Prefill。逐 tick IPC 与全量事件输出成本较高，不能直接据此预估扩大规模后的运行开销。未经确认的容量和线路没有补值。

## 14　后续 SYS-EXP-00B-1 接口需求

允许后续按指令开展拓扑字段、地址归属、共享资源图、容量公式与接口契约准备。每 Stack 8 个 DRAM Die 是研究约束，Base Logic 不计入。仍需确定类型分配、Channel/pCH/Rank 到 Die 的绑定、Bank 与 PU 数、ECG 数、地址译码、面积与可用容量、内部与外部带宽、TSV、命令和数据总线、控制器队列及仲裁。

必须等待真实写可见性、统一供数和共享控制器后才能判定物理争用，等待 GPU、链路、路由与部署证据后才能开展正式性能评估。禁止由局部周期外推吞吐、加速比或最终 Die 配比。[缺口清单](missing_parameters_updated.csv)

## 15　代码保护及可复现性

[保护检查](protection_check.json) 对比 HEAD、状态、tracked diff 和 13,483 条文件摘要，保留原有 5 个未跟踪目录。新代码位于 ../sys-exp/cosimulation，批次内保留 [源码副本](source/) 和 [校验表](artifact_checksums.sha256)。每次复现创建新目录，依赖原工作区与本机缓存。宿主开销、临时路径和文件时间不要求逐字节相同。

```bash
cd {D}
sha256sum --quiet -c artifact_checksums.sha256
bash reproduce.sh
```

## 16　最终结论

|准入项|结论|适用边界|
|---|---|---|
{gate_table}

[图 8](figures/figure_08.pdf) · [验收明细](acceptance.csv)

**需研究者确认的事项**包括是否接受 B 作为下一阶段的接口基线，以及真实内部数据口、写可见性与共享仲裁的验证标准。建议保留 B 的单一时间归属，先确认硬件通路再评估容量和性能。ATT 仍为 ready_for_review，Balanced 仍为评审候选。工作停在 SYS-EXP-00B-0。
''')
if __name__=='__main__':protection();acceptance();report()
