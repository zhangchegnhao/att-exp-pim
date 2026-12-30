from readiness import *
import platform,subprocess
checks()
def md(name,title,body):
    (D/(name+'.md')).write_text('# '+title+'\n\n'+body.strip()+'\n')
def grid(header,records):
    return '\n'.join('|'+'|'.join(map(str,r))+'|' for r in [header,['---']*len(header),*records])
def records(name):return [json.loads(x) for x in open(D/name)]
def put(name,data):md(name,name.replace('_',' '),data)
rows('backend_instance_inventory.csv','path process instance controller state evidence','''
Normal|B0 Python → hbm 子进程 1|Backend(NORMAL) → Native|PIMDRAM 原控制器|独立队列与刷新|cosimulation/prototype.py Chain
ATT|B0 Python → hbm 子进程 2|Probe → Backend(ATT) → Native|另一 PIMDRAM 控制器|独立 CAS 代理与 Python S0|cosimulation/attention.py Probe
EXP|B0 Python 进程内动态库|Die → Stream → device|本地 Stream::memory/supply|独立 IDRAM 与 L32|ramulator_bridge/ecg.cpp
GPU 与链路|B0 Python|GPUAdapter 与 MemoryAdapter|事件资源锁|MOCK_GPU / MOCK_LINK|cosimulation/prototype.py
1A 三入口|同一 Python 进程与 libdie.so|每个独立场景一个活动 IDRAM|Domain::run 每通道一个 Ctrl|共享命令、开行、刷新、版本与完成队列|source/system_run.py 和 source/domain.hpp''')
dump('current_resource_domain_map.json',dict(baseline='SYS-EXP-00B-0',engine='EventEngine',instances=getcsv('backend_instance_inventory.csv')[:4],
    old_shared='event dependencies and logical locks only',new=dict(engine='EventEngine',ports=ports,instance='one active IDRAM',bindings='controller_binding.csv')))
rows('integration_gap_analysis.csv','topic before action residual','''
Normal|原读回调，写只到突发结束|单域 UID 完成队列与行内版本|原生写确认缺失
ATT|CAS 后追加 S0|保留 Run，接局部列端口|硬件列间距与窗口标定
EXP|私有 IDRAM|保留 Die 与 FIFO，绑定统一服务|同 BG 可持续率待证
共享资源|系统锁|按映射共享 CA、队列、刷新与开行表|真实拓扑待证
时钟|独立后端按需推进|单调 ps 和同域持续推进|长期非阻塞调度未测
GPU 和外链|Mock|沿用阻塞边界|完整性能禁止''')
md('existing_cosimulation_audit','B0 实例与调用路径复核','''
以 ../../SYS-EXP-00B-0/run01 为对照，核验其架构决策、接口、时钟、供数、计费、状态、缺口和摘要。SYS-EXP-00A 对应 ../../SYS-EXP-00/audit-01。源码路径分别相对 sys-exp 和 moe-pim-research。

```text
cosimulation/prototype.py Chain → simulator/framework.py EventEngine
  ├─ GPUAdapter / MemoryAdapter → Mock 时长与逻辑资源
  ├─ contracts.Backend(NORMAL) → native.Native → hbm 子进程 A → driver.cpp → MemorySystem
  ├─ attention.Probe → Backend(ATT) → Native → hbm 子进程 B → 另一 MemorySystem → S0 → Run
  └─ run_phase_b.Die → local_streaming_backend → 原 libdie.so → Stream → 自建 Device 与 IDRAM
```

原 driver 接收读完成，WR 依据 nCWL+nBL 估计突发末尾。两个 Native 各自维护时间、拒绝重试及命令日志。EXP 的 Stream 管自己的开行、刷新和本地 L32 供给。因此连续任务的单后端保持与逻辑互斥不能证明三个后端争用同一 CA。沿用串行父边、Ledger、精确时钟换算、ATT 提交接口、EXP 片段标签、上游队列和 Mock 边界。跨入口的物理状态由新控制器统一负责。

[复跑矩阵](b0/experiment_status.csv) 保留旧准入缺口。原 Ramulator2 从 b7c7027 快照独立构建运行 DDR4 控制，AttAcc Bank Trace 和短序列、LLMSimulator 默认算例分别在副本运行。见 [原始复现](b0/simulator_reproduction_results.csv)、[回压](b0/backpressure_validation.json)、[持续状态](b0/persistent_state_tests.json)、[计费](b0/latency_accounting_tests.json) 及 [18 项比较](logs/regression.log)。历史基线不计入本轮统一域时长。
''')
rows('topology_parameter_sources.csv','parameter value status source scope','''
Stack|8 DRAM + 1 Base Logic|ARCHITECTURAL_ASSUMPTION|任务书 Task 02 与 topology.yaml|单栈夹具
Channel 与 pCH|16 × 2|VERIFIED|attacc_bank.yaml 与 JESD238A §3.1|模型与标准接口
Rank BG Bank Row Col|2 × 4 × 4 × 16384 × 32|VERIFIED|src/dram/impl/HBM3-PIM.cpp HBM3_8Gb_2R 与 Device 构造断言|模型几何
字节地址|Ch pCH Ra BG Ba Ro Co + 5 offset bits|VERIFIED|src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp 的 HBM3PIMMap|4096 个原生译码比较
逻辑行与地址空间|1024 B 与 16 GiB|DERIVED|上述几何乘 32 B|不推导可用容量
Die 绑定|4 Normal + 2 ATT + 2 EXP|ARCHITECTURAL_ASSUMPTION|source/topology.yaml slices|每 Die 8 个逻辑切片
控制器|每 Ch 1 个，32 outstanding，R 组 4|ARCHITECTURAL_ASSUMPTION|source/domain.hpp Ctrl|研究仲裁
命令总线|每 Ch 共用 1 个保守槽|ARCHITECTURAL_ASSUMPTION|JESD238A §3.1.2–3.1.3 与 Domain::command|合并行列发令槽
数据总线和 TSV|每 pCH 1 对，同步预留|ARCHITECTURAL_ASSUMPTION|Domain::run|TSV 数量和串并行方式未标定
S0|16 B/ATT 拍，实验限速 8|VERIFIED|att_dram.integrated.model.hardware 与 core.Domain|仿真设定
L32|每 Bank 32 B/EXP 拍，每 BG 至多 4 路|VERIFIED|resources.fixture 与 stream.inc|候选设定，E_limit 仅 1 路
tCK 与 PU|769 / 2000 / 1000 ps|VERIFIED|unified_clock_validation.json|配置与运行期比对
刷新|nREFI 5070，nRFC 456|VERIFIED|all_bank_refresh_hbm3.cpp 与 IDRAM|通道排空为研究策略
提交屏障|末尾加 nWR 21 拍|ARCHITECTURAL_ASSUMPTION|Domain::run 和 complete|写恢复量取自模型，提交策略为研究扩展
物理有效容量与实装 PU|N/A|BLOCKED|missing_parameters_updated.csv|缺封装、工艺与资源预算''')
topology_text='''
**ARCHITECTURAL_ASSUMPTION**。采用一个 Base Logic 和八颗 DRAM 的测试栈。D0–3 为 Normal，D4–5 为 ATT，D6–7 为 EXP。以 (PC0/R0, PC0/R1, PC1/R0, PC1/R1) 为索引顺序，Ch0–7 取 (0,4,1,6)，Ch8–15 取 (2,5,3,7)。每个切片有 4 BG × 4 Bank。这样能在同一通道触发三路命令竞争，保留每个计算夹具所需的完整 16 Bank，且将切片均分以便检查漏配与别名。每颗 128 个逻辑 Bank 的均分只服务于地址试验。切片序号为 4 × Ch + 2 × pCH + Rank，Rank 不能单独定位 Die。

[JEDEC JESD238A](https://studylib.net/doc/28550091/jesd238a-hbm3) §3.1.1–3.1.3、表 3–4 为接口核对依据，所读为标准的公开镜像。通道与 Die 可为多对多，两个 pCH 有各自数据位并共享通道的命令线。标准支持行、列命令半独立发射。本模型将它们合成一个槽，ACT 保留两整数拍，可能放大竞争。表 4 的 SID 寻址不构成本项目 Rank 与实际堆叠层的对应证据。标准未证实这里的 Die 分组、TSV 编组、局部传送或写提交策略。

选中 AttAcc 的 attacc_bank.yaml、HBM3-PIM.cpp 和 HBM3PIMMap::apply，结合仓库 docs/attacc_dram_analysis.md。地址从低到高为偏移 0–4、列 5–9、行 10–23、Bank 24–25、BG 26–27、Rank 28、pCH 29、Ch 30–33。直接调用设备映射器绕开示例 Trace 前端的地址上限。配置可以改变 Die 类型、切片归属、测试切片和队列深度。原生几何、两组各八通道、八颗均分约束及三入口适配在本实现固定，策略文本为说明项。更换几何须同步修改译码和约束测试。

实际封装图、总线复用、ECC/冗余、面积损失、可用容量、PU 数量和本地端口持续服务率均未确定。禁止把逻辑地址空间用于正式驻留判断。变更假设后需重跑 A 至 G 组。
'''
md('topology_assumption_register','拓扑假设、依据与失效条件',topology_text)
domain_text='''
系统由 EventEngine 串行发令。每个独立实验创建一个活动 Domain，三个入口共享其地址译码和 IDRAM。Factory 初始化 MemorySystem 后只使用其 IDRAM 和 Mapper，原控制器不再独立 tick。源文件 domain.hpp 维护逐通道 Ctrl、每 Bank 的行标记与持有期限、全域递增 UID、按可见时间排序的完成堆和按地址索引的版本表。开行镜像只随原生 ACT/PRE 更新。底层时序状态由原生设备维护。

submit 返回正 UID 表示接受，0 表示队满待重试，−1 表示非法地址、入口、掩码或方向。容量计入已接收而未完成的请求。每拍按接收顺序考察各 Bank 的队首，共享通道内最早满足条件者获得 CA。局部已开行访问可独立占本地口。外部 DQ 与 TSV 同步保留半开区间。回调领取时删除记录，任务完成检查 accepted = completed = RD + WR + internal_access。跨任务不重建或回拨设备。无长期运行内存上界证明，测试批次以进程退出回收原 Factory 对象。

每 5070 拍为所有通道启动维护，各通道等待自身 hold，逐 Bank 在 IDRAM 许可下 PRE，满足最后一次 PRE + nRP 后按两个 pCH 依次发 REFab，再等待末条之后 456 拍。窗口中停止该通道新发令，允许在途完成。C06 验证 16 通道各两条、忙通道等待恢复、读在窗口后发令。多通道同相刷新与合并 CA 可能高估阻塞。没有验证商用刷新延期、温度或逐 Bank 刷新。
'''
md('unified_dram_domain','统一资源域与请求生命周期',domain_text)
path_text='''
- NORMAL_MEMORY_PORT 接受 Normal 地址的读写。控制器执行合法 ACT/PRE、RD/WR，等待 nCL 或 nCWL，在所属 pCH 的 DQ 和 TSV 预留 nBL 拍，传送 32 B。该测试入口从控制器边界起算，未含 GPU 算子。
- ATT_PIM_MEMORY_PORT 接受 ATT 本地读写。KV 经过开行与局部列选择、共享 S0、原输入缓冲及计算。外部 Query 和增量 KV 抵达由 MOCK_LINK 表示，之后 K 提交本地写，V 可暂存 VTB。
- EXP_PIM_MEMORY_PORT 只接受 EXP 权重读。局部列口接 L32、FIFO 和原 MAC。激活广播、分片交换与输出收集保留在 Die 内，跨端点传输交给 MOCK_LINK。

[共享矩阵](resource_sharing_matrix.csv) 按不同 Bank 的资源 ID 交集统计，表示可能共用的连线。实际占用取决于命令。Normal 与 ATT 可同属 PC0，Normal 与 EXP 可同属 PC1，ATT 和 EXP 共享通道控制器、CA 和刷新范围。局部列请求不预留外部 DQ/TSV。当前禁止普通端口直接访问 PIM 所属 Bank，未通过三路访问同一 Bank 人为制造冲突。若需主机直访 PIM，须另证读写权限与一致性。
'''
md('memory_access_path_spec','三种请求路径',path_text)
local_text='''
LRD/LWR 为本研究的控制器操作。目标地址先以普通读写方向查询 get_preq_command，遇到 ACT 或 PRE 必须经 check_ready 和 issue_command。行命中须再检查行号、nRCDRD 或 nRCDWR、Bank 持有期限、刷新、写依赖和端口。局部列选择与本地传输共同占用有限端口，无独立外部 CAS。S0 在每个 ATT 切片共享，32 B 占两个 2000 ps 拍。L32 每 Bank 一个口，32 B 占一个 1000 ps 拍，同 BG 最多四路。限速诊断分别改为四拍或同 BG 串行。端口起点向上对齐 PU 拍，Bank 从发起保持至返回或提交。没有额外已标定的局部列启动参数或内部 tCCD、读写换向与功率限制。移除外部列时序后，不能据此声称局部列时序满足实物规格。

读在端口末尾生成完成记录，写另待恢复。ATT 按有界窗口轮询，返回时间取观察到完成的时刻。EXP 使用原 FIFO 信用，未完成片段不可消费。各自的等待已在执行期间发生，禁止再加一遍端口延迟。
'''
md('internal_pim_port_spec','局部列口的时序与信用',local_text)
md('pim_command_extension','研究命令与原生设备的边界','''
HBM3-PIM.cpp 的 MACAB、MACSB、MACPB 表达原 AttAcc 运算，WRGB、MVSB、MVGB、SFM 对应专用缓冲或 Softmax。它们不返回本项目的逐片段 UID、可见版本和接收信用。以 MAC 命令代替供数还可能重复执行 PU 运算。保留原生设备的行状态机，在独立桥接层定义 LRD/LWR。二者不注册为 JEDEC 指令，也不进入原 RD/WR 计数。底层无实物写确认和完整内容存储。
'''+local_text)
rows('command_resource_ownership.csv','command issuer prerequisites occupancy completion','''
ACT|IDRAM|关闭且 check_ready|通道 CA 2 拍|行开启，列等待 nRCD
PRE|IDRAM|开行且 hold 已过且 check_ready|CA 1 拍|关闭并受 nRP 约束
REFab|IDRAM|维护排空后 check_ready|CA 1 拍，通道维护|末条后 nRFC
RD|IDRAM|Normal 行命中且 check_ready|CA 1 拍，DQ+TSV nBL|nCL+nBL
WR|IDRAM|Normal 行命中且 check_ready|CA 1 拍，DQ+TSV nBL|nCWL+nBL+nWR 模拟屏障
LRD|研究控制器|匹配行，RCD，端口与信用可用|S0 或 L32，Bank hold|末拍完成
LWR|研究控制器|ATT 行匹配且允许写|S0，Bank hold 至提交|末拍加 nWR''')

write_text='''
按对齐的 32 B 地址维护版本。请求生成后遇满重试，接受后按 Bank 排队，合法发令才预留传输。普通写从 WR + nCWL 起传 nBL，局部写以 S0 末尾为准。末尾再等 nWR × 769 ps，版本递增与完成回调同时发布。读可提前排队，同址未提交时禁止发令，其他地址同 Bank 也受持有期限制。该屏障保守地将写恢复用于版本提交，不能据此确定芯片一致性点。valid_B 只表示有效载荷，不模拟部分字节合并和存储内容。

C01 中生成与接受均在 0 ps，WR 在 15,380 ps，数据在 19,994–21,532 ps，至 37,681 ps 才提交。提前 1 ps 仍无写完成和新版本。同址读最早在 37,681 ps 发令，53,830 ps 返回版本 1。异址读保持版本 0。另测四笔并发写、同址两写后读回版本 2、内部写后读和刷新跨越写恢复。见 [写测试](write_visibility_tests.csv) 和 [时间戳](read_after_write_validation.json)。

外部增量输入由 Mock 链路交付。K 本地写完成后才进入后续 QK 读取。V 的 VTB 可见点与阵列持久化分离，结束时 drain，检查每笔掩码写的版本并抽读第一个事务。EXP 输入在广播结束后可消费，输出按 tile 保留 ready/start/end，最后收集完成才允许上层回传。没有另行假设一次阵列输出写回，也没有验证 GPU 缓存一致性。
'''
md('write_completion_semantics','写入、可见性和消费者边界',write_text)
att_text='''
保留 ATT-EXP-06 的 Extended-M6、Layout D、T1/T2/T4/T8 选择、VTB、Shared Softmax、R0、SRNU 和原 Buffer。source/att_port.py 用 Local.submit 替换供数边界，按 Bank 偏移叠加切片基址，最多 16 项一窗，实际峰值 8，排空再提交下一窗。每个返回时间交还 Run，S0 已由控制器预留。窗口屏障和按 HBM 拍轮询可能延后观察时刻。系统测试还使用原 AppendKV 与保留的 VTB。

固定 Hq=32、维度 128、上下文 128，Hkv 为 32、4、1。D01–03 选 T1、T8、T8。T2/T4 未另做本次耦合覆盖。D02 在 Bank 和阶段上比对返回与 WORD_READY 前缀数量，在 Bank/块内核对每字的八次发射，并按头验证 SCORE_READY、Softmax、权重和 PV 的先后。8,192 字、65,536 次发射、128 条依赖链，原数值夹具 4,096 元素均过阈值。此检查不声称每个操作数具有独立内容标签。见 [依赖](att_dependency_validation.json) 及 [数值](logs/D02_map.json)。

从 B0 到本轮移除了普通 CAS 返回后再走 S0 的串接，加入端口对齐、Bank 持有、按通道排空刷新和候选仲裁。三种形状的读量未变，周期差为联合模型差异。D04 仅限制供数，未调整 PU 发射规则。
'''
exp_text='''
保留 Balanced、G4、Layout B、L32、E3。source/build.sh 在临时目录保留原 Device 构造、映射、Stream 的片段生成、信用、消费及 Die 调度，给 Fragment 增加域 ID 并提高 Trace 行上限。移除创建私有 Device 的入口，device() 返回活动实例。用 stream.inc 替换 Stream::memory 和 supply，统一域执行 ACT/PRE/REF 及本地权重授予。原行调度及本地轮询不再重复运行。见 [桥接差异](logs/bridge.diff) 和 [FIFO 差异](logs/fifo.diff)。

每个已生成片段持有独立 UID，拒绝时保留原请求。E01 按 fragment 与原 MAC beat 一一连接，再核对矩阵、Bank、地址范围、生成至消费的时间次序。Gate、Up、Down 各 98,304 个 32 B 片段，合计 9,437,184 B。768 次 Gate→SiLU 检查通过。输入广播于第 266 拍结束，首 Gate MAC 在 282 拍，首 SiLU 开始于 624 拍。最后一块输出在 239,618 拍就绪，239,650 拍完成收集。全量逐片段日志仅覆盖 E01，其他组核对守恒与资源边界。E03 四 ECG 使用 16 Worker，限速实验只将 BG 的可用端口缩至一路。

新控制器将 Bank 持有到完成并按 HBM 拍重新授权。相较原直接 L32 供给另有 PU 边沿对齐、跨 Bank 共享队列、刷新和仲裁次序的变化。E03 受 32 项共用队列和固定提交次序影响，出现大量满队列重试。短测未出现丢失，不能推出长期公平性。没有对旧执行时间再叠加新时序。
'''
md('att_unified_backend_adapter','ATT Run 数据依赖',att_text)
md('exp_unified_backend_adapter','EXP Die 数据依赖',exp_text)
lat=getcsv(OLD/'latency_ownership_matrix.csv')
for x in lat:
    key=x['category']
    if key=='Local Memory Access':x.update(PU='提交与接收',DRAM='LRD/LWR 和 S0 或 L32',owner_or_rule='统一域只预留一次')
    if key=='Resource Queue Time':x.update(DRAM='Ctrl 和 Bank 等待',owner_or_rule='计数器可重叠，禁止相加')
    if key=='DRAM Timing':x.update(DRAM='IDRAM 加统一控制器',owner_or_rule='同一请求只走一个服务路径')
    if key=='Pure Compute PU':x.update(owner_or_rule='原 PU 的实际运行跨度已经含供给等待')
    if key=='Synchronization Time':x.update(owner_or_rule='内部屏障由 PU 负责，外部由阻塞边与 MOCK_LINK 负责')
    x['source']='system_run.py Chain.record + contracts.Ledger'
table('updated_latency_ownership_matrix.csv',lat)
rows('updated_memory_accounting_matrix.csv','access execution external_charge status','''
Normal GPU RD|IDRAM RD + DQ/TSV|32 B 一次|架构测试
GPU WR|WR→突发→恢复→版本|32 B 一次|模拟可见
ATT KV|LRD/LWR + S0|0|逻辑 mask 与 32 B 区分
VTB 旁路|本地缓冲，排空才发 LWR|0|旁路不计阵列写
EXP 权重|LRD + L32 + FIFO|0|每 UID 32 B
EXP 内部广播和收集|Die.fabric|0|含在 Die 时长
外部激活|MOCK_LINK|按方向和字节一次|不计入 DQ 实测
GPU inclusive|未接入|禁止再加同次访存|BLOCKED
原 AttAcc|独立实验|不进入统一域|基线''')
gaps=getcsv(OLD/'missing_parameters_updated.csv')
changes={
'ATT internal completion':('统一域 LRD/LWR 与 S0','实物局部列间距、回传和信用','只验证模型因果','测量 S0 和行切换'),
'EXP shared ingress':('统一控制器授予和 FIFO UID','实物 Bank 与 BG 可持续并发','局部速率未标定','复核多 Worker 同时读'),
'WR commit':('末尾加 nWR 的版本屏障','原生完成和跨设备可见点','真实写确认未知','提供写栅栏协议和 RAW 测量'),
'shared arbiter':('16 通道 Ctrl，R01–07','目标 CA、控制器与 TSV 共享图','只能解释候选竞争','按真实资源 ID 重验'),
'rank/Ch/pCH to die':('64 切片候选映射','封装译码与 SID 关系','无实物绑定','获取封装和地址图'),
'TSV and buses':('每 PC 同步占用 DQ 和 TSV','TSV 复用和并发规则','外部争用未标定','核实通道与垂直链路'),
'EXP selection':('已锁定 Balanced G4 B L32 E3 用于集成','正式硬件签核','不能冻结','研究者评审供给及代价'),
'KV lifecycle and runtime':('两步 Append 和跨层测试','峰值工作集与全层生存期','正式驻留未证','核实各 Die 实际容量')}
for row in gaps:
    if row['parameter'] in changes:
        ev,miss,impact,action=changes[row['parameter']]
        row.update(existing_evidence=ev,missing_evidence=miss,impact=impact,recommended_resolution=action)
        if row['parameter'] in ['ATT internal completion','EXP shared ingress','WR commit','shared arbiter']:
            row.update(current_status='ASSUMPTION',required_by='physical '+row['required_by'])
table('missing_parameters_updated.csv',gaps)
rows('metric_dictionary.csv','metric unit scope source definition','''
ACT PRE RD WR refresh|commands|全部通道|Domain::command|实际 issue_command 次数，refresh 是 REFab 条数
internal_access|transactions|局部端口|Domain::run|LRD 与 LWR，独立于 RD WR
accepted rejected completed pending|requests/attempts|每场景|add complete stats|拒绝统计满队列重试次数，非法请求另记，pending 为已接收减完成
bank_busy_ps|N/A|Bank|缺物理忙闲状态|hold 不是阵列利用率
queue_to_issue_ps|ps|逐请求累加|Domain::run|接受至列操作发起，含仲裁
command_busy_ps|ps|各通道累计|Domain::command|ACT 两拍其余一拍
external_busy_ps local_busy_ps|ps|各资源累计|Domain::run|有效区间长度之和，不含对齐空洞
conflicts arbitration_ps|次与 ps|被扫描的 Bank 队首|Domain::run wait|失败检查计数乘 769 ps，未含排在同 Bank 后部的请求及维护停发
refresh_block_channel_ticks|通道拍|维护|maintenance|各通道处于维护阶段的拍数之和
logical_read_B logical_write_B|B|每场景|valid_B|按有效长度计
physical_read_B physical_write_B|B|每场景|Domain::run|每事务 32 B，含掩码填充，不含 ECC
external_B internal_B|B|每场景|Domain::run|外部 RD/WR 与内部 LRD/LWR 互斥
cycles finish_ps|本地拍与 ps|PU 任务|ATT Run 或 Die|含等待，未折算 GPU 性能
issue_cycles mac_busy_cycles macs|发射拍与 MAC 次|ATT 各发射或 EXP 各 Worker|Run 与 Stream|并行累计，纯算术关键路径 N/A
memory_wait weight_supply_stall_cycles|本地拍|各 PU 累计|Run 与 Stream|供数等待，不与总周期相加
fifo_wait pcontext_wait fifo_peak|拍与项|ATT|Run|缓冲或上下文等待及 FIFO 峰值
queue_full_cycles fifo_full_cycles allocated_peak_bytes weight_fifo_peak_bytes|拍与 B|EXP|Stream|队满、缓冲满、分配峰值及已到达数据峰值
correctness|异常次数|限定检查集合|correctness_summary.csv|不外推至其他负载''')
rows('correctness_summary.csv','metric observed_violations scope evidence','''
Dependency Violations|0|D02 前缀及头依赖，E01 片段和 SiLU|independent_checks.json
Resource Violations|0|21 组区间及 D01–04/E01 局部端口|resource_arbitration_validation.json
Address Mapping Violations|0|4096 地址，另有 7 次预期拒绝|independent_checks.json
Write Visibility Violations|0|版本断言与提前读取负测|read_after_write_validation.json
Lost Requests|0|R01–07 三组夹具|resource_arbitration_validation.json
Duplicate Completions|0|R01–07 三组夹具|resource_arbitration_validation.json
Double Accounting Violations|0|阻塞账本，另有 3 次预期拒绝|double_accounting_validation.json''')

replay=read('replay_comparison.json') if (D/'replay_comparison.json').exists() else None
if replay:assert replay['status']=='PASS' and replay['matches']==33
rows('acceptance_checklist.csv','id item status evidence','''
01|Architecture B|PASS|existing_cosimulation_audit.md
02|PU 微架构不变|PASS|logs/fifo.diff
03|唯一活动 IDRAM|PASS|source/domain.hpp
04|8-Hi 参数化|PASS|heterogeneous_stack_topology.yaml
05|资源唯一|PASS|resource_instance_registry.json
06|通道与 Die 绑定|CONDITIONAL_GO|topology_assumption_register.md
07|访问分路径|PASS|memory_access_path_spec.md
08|状态与仲裁|PASS|resource_arbitration_validation.json
09|独立通道隔离|PASS|resource_isolation_validation.json
10|流量分账|PASS|internal_external_traffic_tests.json
11|写可见性|CONDITIONAL_GO|read_after_write_validation.json
12|ATT 接入|PASS|att_dependency_validation.json
13|EXP 接入|PASS|exp_dependency_validation.json
14|供数反压|PASS|exp_unified_supply_results.csv
15|跨域守恒|PASS|resource_arbitration_validation.json
16|持续状态|PASS|unified_persistent_state_tests.json
17|刷新影响范围（候选）|PASS|logs/writes.csv
18|无已知重复计费|PASS|double_accounting_validation.json
19|全局时钟|PASS|unified_clock_validation.json
20|原回归|PASS|regression_results.json
21|独立复现|'''+('PASS|replay_comparison.json' if replay else 'NOT_VALIDATED|reproduce.sh')+'''
22|无系统级优化|PASS|source/system_run.py''')
for sheet in ['acceptance_checklist','gate_table','experiment_status','correctness_summary']:
    for row in getcsv(sheet+'.csv'):assert (D/row['evidence']).stat().st_size
figures=['异构栈','地址归属','三种访问路径','首笔返回','ATT 供数','EXP 供数','CA 仲裁','写可见性','持续状态','Legacy 回归','分级准入']
for i in range(1,12):
    for ext in ['svg','pdf','png']:assert (D/f'figures/fig_{i:02}.{ext}').stat().st_size>1000
fig_index=grid(['图号','内容','格式'],[[i,title,' · '.join(f'[{ext.upper()}](figures/fig_{i:02}.{ext})' for ext in ['pdf','svg','png'])] for i,title in enumerate(figures,1)])
reg=read('regression_results.json')
prot=read('source_protection_manifest.json')
aa=getcsv('att_unified_supply_results.csv')
ee=getcsv('exp_unified_supply_results.csv')
basea=getcsv('b0/attention_supply_tests.csv')[:3]
basee=getcsv('b0/expert_supply_tests.csv')[:3]
at=grid(['用例','形状','B0 代理拍','统一域拍','差值','等待拍合计','FIFO 等待拍','内部读 B'],[
 [x['case'],x['kind'],basea[i]['cycles'] if i<3 else '—',x['cycles'],int(x['cycles'])-int(basea[i]['cycles']) if i<3 else '—',x['memory_wait'],x['fifo_wait'],x['read_B']] for i,x in enumerate(aa)])
et=grid(['用例','任务','B0 局部拍','统一域拍','差值','累计权重等待拍','片段','队满重试'],[
 [x['case'],x['tasks'],basee[i]['cycles'] if i<3 else '—',x['cycles'],int(x['cycles'])-int(basee[i]['cycles']) if i<3 else '—',x['weight_supply_stall_cycles'],x['returned'],x['dram_rejected']] for i,x in enumerate(ee)])
rt=grid(['组','独立 CA 等待','共享 CA 等待','候选 CA 等待','候选完成','拒绝重试','外部 B','内部 B'],[
 [rr[2]['case'],*[x['ca_denials'] for x in rr],*[rr[2][k] for k in ['completed','rejected','external_B','internal_B']]] for rr in zip(*[getcsv('cross_domain_resource_tests.csv')[i:i+7] for i in (0,7,14)])])
host=getcsv('host_runtime.csv')
ht=grid(['阶段','墙钟秒','最大 RSS KiB'],[list(x.values()) for x in host])
gates=read('integration_readiness_updated.json')['gates']
gt=grid(['项目','判断','有效范围'],[[x['item'],x['status'],x['scope']] for x in gates])
p=read('unified_persistent_state_tests.json')['tests']
pt=grid(['序列','事件','接收','完成','待处理','REFab','外部 B','内部 B'],[[k,p[k]['events'],*[p[k]['stats'][s] for s in ['accepted','completed','pending','refresh','external_B','internal_B']]] for k in ['token','layer','repeat']])
reftext=('与独立批次 '+replay['reference']+' 比较，[33 个确定性输出](replay_comparison.json) 的 SHA-256 全部相同，覆盖映射、请求、依赖、跨层和跨步序列。比较不含宿主时间、路径、图形元数据或报告。' if replay else '当前批次尚未与另一独立批次比较。')
debug=('''[编译记录](logs/attempt1_stats.log) 保留早期 Stats 名冲突，已改名为 DomainStats。[旧供数结果](logs/first_fifo/exp_unified_supply_results.csv) 中初版循环等到较早片段返回才继续提交，未体现全部在途压力。修复后遍历所有已生成片段，遇满才停，四专家的重试压力显著增加。该目录数据不纳入矩阵。[重复测试记录](logs/attempt2_repeat.log) 中场景名称进入事件内容导致首次全等检查失败。重跑使用同名输入，保留完整事件及版本记录全等断言。首次独立复跑已完成测试但当时报告脚本尚未生成，补齐后重做核验、渲染与打包。''' if (D/'logs/attempt1_stats.log').exists() else '开发阶段的失败与修正保存在 run01 报告第 16 节。')
inputs=['attacc_bank.yaml','src/dram/impl/HBM3-PIM.cpp','src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp','src/dram_controller/impl/refresh/all_bank_refresh_hbm3.cpp','libramulator.so']
dump('experiment_manifest.json',dict(experiment='SYS-EXP-00B-1A',batch=D.name,commit=prot['head'],architecture='B',
    entry='bash reproduce.sh',source='source.sha256',checksum='artifact_checksums.sha256',python=platform.python_version(),
    compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
    reference='../../SYS-EXP-00B-0/run01',selected='third_party/attacc_simulator/ramulator2',selected_sha256={f:sha(R/f) for f in inputs},
    original_bridge_sha256={k:sha(Path('ramulator_bridge')/k) for k in ['ecg.cpp','ecg_stream.h']},
    config='unified_backend_config.yaml',timing=read('unified_clock_validation.json')['domain_ps'],
    topology=cfg['classification'],mock=['GPU','LINK'],candidates=['ATT-EXP-06','Balanced G4 Layout B L32 E3'],
    matrix=dict(Counter(x['status'] for x in getcsv('experiment_status.csv'))),prior_matrix=reg['previous_matrix'],
    figures=figures,metrics='metric_dictionary.csv',host=host,independent_matches=replay['matches'] if replay else None,
    status='CONDITIONAL_GO',physical_validation=False,frozen=False,started_1B=False))
md('SYS-EXP-00B-1A_report','SYS-EXP-00B-1A　统一异构 HBM 拓扑与 DRAM 资源域闭环验证',f'''
批次 `{D.name}` · Architecture B · 单栈架构模拟 · **CONDITIONAL_GO**

[实验矩阵](experiment_status.csv) · [22 项验收](acceptance_checklist.csv) · [分级准入](integration_readiness_updated.json) · [缺口登记](missing_parameters_updated.csv) · [11 图总览](figures/overview.png) · [复现入口](reproduce.sh)

## 1　结论与证据范围

**在候选拓扑下，三类访问能够共用一个 DRAM 时序域，两类原计算后端都受到有限供数的约束。** GQA 的 S0 可用宽度减半时，任务从 34,233 增至 52,614 个 ATT 拍。单专家的同 BG 可用路数从四路限制到一路，任务从 239,650 增至 654,507 个 EXP 拍。两项干预分别只改变域内供数资源，计算规则保持原样。

A–H 共 51 项按各自测试范围通过，F 组含 21 个独立运行。架构层通过了闭环、仲裁和持续状态诊断。商业封装映射、本地列口、芯片写确认、GPU 和链路仍缺必要证据，详见 [范围外项目](outside_scope.csv)。L4、L5 均为有条件准入。L6 和正式端到端模拟维持 NO_GO。没有冻结硬件，也未启动 1B。

## 2　Architecture B 接口基线

SYS-EXP EventEngine 是唯一系统调度者，按严格阻塞父边确定下一任务起点。ATT Run、EXP Die 分别推进本地计算，统一域使用 AttAcc 修改版 Ramulator2 HBM3-PIM。原版 Ramulator2 为控制组，原版 AttAcc 为独立基线，LLMSimulator 为参考。三者的基线运行均与统一域分开。

[B0 实例审计与调用图](existing_cosimulation_audit.md) 说明先前 Normal 和 ATT 各有一个独立驱动子进程，EXP 有进程内的私有设备。[新桥接](source/build.sh) 将三入口放到同一进程的同一动态库。系统测试核对底层指针和事件跨度。GPU 和链路只用显式 MOCK_GPU、MOCK_LINK。没有对真实推理请求安排流水化或跨任务重叠。

## 3　HBM3 物理组织与证据等级

[参数来源表](topology_parameter_sources.csv) 中 VERIFIED 表示相应来源内可复核，例如运行时配置。DERIVED 来自已知几何。ARCHITECTURAL_ASSUMPTION 表示研究假设。原生配置 HBM3_8Gb_2R 与 HBM3_5.2Gbps 给出 16 通道 × 2 pCH × 2 Rank × 4 BG × 4 Bank。每 Bank 为 16,384 行，每行 32 个 32 B 列事务。模型的地址跨度为 16 GiB。未从预设名反推异构芯片的裸片密度或有效容量。

## 4　逻辑资源与 Die 映射

{topology_text}

共 1,024 个不同的分级 Bank ID。[边界测试](address_checks.json) 完成 2,048 次首尾译码往返、7 次预期非法拒绝。[独立检查](independent_checks.json) 直接调用原生 Mapper，对每个 Bank 的首列、第二列、下一行与末列逐字段核对，4,096 个样本无别名。全域唯一性还由不相交位域和显式分级键保证，未穷举 16 GiB 内容。

![候选拓扑与通道归属](figures/fig_02.png)

## 5　统一 DRAM 资源域

{domain_text}

[实例清单](resource_instance_registry.json) · [切片绑定](controller_binding.csv) · [Bank 绑定](channel_die_mapping.csv) · [后端配置](unified_backend_config.yaml)

## 6　Normal、ATT、EXP 数据路径

{path_text}

## 7　内部 PIM 操作与完成回调

{local_text}

[原命令分析](pim_command_extension.md) 与 [资源归属](command_resource_ownership.csv) 列出了原 PIM MAC 与本次局部访存的语义差异。对 D01–D04 的 90,112 次事务和 E01 的 294,912 次事务独立复核端口区间，无非法交叠。E01 同 BG 同拍观察到的最大授予数为 4。

## 8　写完成与可见性

{write_text}

![写恢复与读回](figures/fig_08.png)

## 9　Attention 闭环

{at}

{att_text}

D02→D04 的累计供数等待由 171,417 增至 319,154 拍，MAC 仍为 1,048,576 次。各形状 FIFO 峰值为 4，均出现非零等待。GQA 与 MQA 的实际访问字节相同，缓冲和上下文等待不同。不能仅由 KV 头数推算完成时间。[原始供数表](att_unified_supply_results.csv) · [逐请求记录](att_unified_request_trace.jsonl)

## 10　Expert 闭环

{et}

{exp_text}

E01 分配峰值 256 B、已返回权重峰值 32 B、在途峰值 8，三者口径不同。E_limit 保持 4,718,592 次 MAC，供数等待从 661,749 增至 2,321,632 拍。旧模型的原生和零注入单专家均为 159,739 拍，见 [B0 复跑](b0/expert_supply_tests.csv)。[统一域结果](exp_unified_supply_results.csv) · [逐片段证据](exp_unified_request_trace.jsonl)

## 11　跨域竞争与隔离

{rt}

R01–03 依次为 Normal、ATT、EXP。R04–06 为 Normal+ATT、Normal+EXP、ATT+EXP。R07 三路共同提交。独立、共享、候选的切片号按 Normal、ATT、EXP 顺序分别为 (0,5,11)、(2,1,3)、(0,1,3)。独立组用三个通道。后两组同在 Ch0，Normal 分别与 EXP、ATT 同 pCH。由于局部读取不用 DQ，后两组出现相同 CA 计数符合路径定义，不能据此推断实物 TSV 无争用。诊断把队列降至 4 项以验证拒绝与重试。

独立组混合访问每路的每笔返回时刻均与单跑一致。CA 等待包含同一路内部竞争及 ACT 的第二拍，故独立组计数不必为零。R07 候选在 S0.C0.CA 观察到 27 次发令等待，外部只有八笔 RD，16 笔内部访问走本地口。423 次拒绝均为尝试，最终接收和完成各 24 笔。区间复核覆盖 Bank、CA、DQ、TSV 与本地口。R 组短测未跨刷新点，刷新范围由 C06 与 G 组单独验证。人工并发不代表推理调度或论文性能。

[仲裁记录](shared_resource_contention_trace.jsonl) · [隔离逐笔对照](resource_isolation_validation.json) · [冲突区间验证](resource_arbitration_validation.json)

## 12　跨任务持续状态

{pt}

[两步序列](cross_token_resource_trace.jsonl) 在同一实例执行 Normal 写 → ATT → Normal 读 → EXP → ATT，中间保留外部阻塞边。两次 Append 各提交 32 条 K 写并读回，第二步复读上一步的 32 个 K 事务。VTB 活动项由 4 增至 8，旁路由 1,024 增至 2,048 B。最终排空发出 512 条局部 V 写，抽读版本 1。[KV 记录](kv_append_visibility_trace.jsonl) 中 step 在 VTB_VISIBLE 代表宿主从 0 起的步序，内存明细的 step 为原 Append 后的从 1 起计数。

[两层测试](cross_layer_resource_trace.jsonl) 使用 Ch0、Ch1 的不同切片，每层执行完整小链并排空。日志行状态字段为固定 Bank 0、16、48 探针，第二层不将这些探针解释为本层全部 Bank。域状态与时钟持续，任务局部计算对象可重新创建。阻塞边界没有未决请求，额外 handoff 夹具让两笔请求同时在途，再核实返回和同一开行二次读取无新增 ACT。刷新合法关闭旧行，不能要求每次切换后行仍开启。重复运行对完整事件和版本序列做全等比较。

## 13　全局时间与访存计费

运行期直接核对 IDRAM tCK=769 ps，ATT=2,000 ps，EXP=1,000 ps。域用整数 ps，系统事件用分数 ns。采用向上取整，覆盖零、一拍和超过一万亿拍的换算。读取只有在完成回调领取后才能消费，每个 UID 只领取一次。任务跨度已含时钟对齐、访存、局部搬运与等待。各 Bank、Worker 和通道累计值不可加到关键路径。Ledger 对 ATT、EXP、GPU 的重复记账负测均拒绝，逐事件验证首尾衔接。

两步链逻辑写 4,128 B、物理写 18,464 B，差额来自部分写占完整事务。DRAM 外部 64 B 只含 Normal 的一读一写，Mock 激活传输独立记录。真实 Bank 忙时、利用率、带宽、功耗和纯算术关键路径为 N/A。见 [指标字典](metric_dictionary.csv)、[正确性](correctness_summary.csv)、[时延归属](updated_latency_ownership_matrix.csv)、[访存归属](updated_memory_accounting_matrix.csv)、[时钟](unified_clock_validation.json) 和 [重复计费](double_accounting_validation.json)。

## 14　原模块回归与保护

每轮 15 项 ATT、203 项主测试、12 项补充测试，两轮各 230 项均通过。原模式六个 ATT 和三个 EXP 用例的本地周期、读字节与基准一致。SYS-EXP-00A 重跑 58,953 个 Mock 控制事件。B0 复跑保留 59 项 PASS 和 4 项原有 BLOCKED，18 项关键输出与历史文件逐字节相同。H04 通过表示基线保持，旧缺口未被重写。

原仓库提交为 `{prot['head']}`。前后核对 {prot['lines']['files.sha256']:,} 个研究文件和 {prot['lines']['sys.sha256']:,} 个既有系统文件，Git 状态与差异无变化。原有五个未跟踪结果目录保留，ATT-EXP-06 仍为 ready_for_review。排除范围见 [保护清单](source_protection_manifest.json)。[保护结果](protection_check.json) · [回归结果](regression_results.json)

## 15　模拟器运行开销与复现

{ht}

宿主五阶段顺序墙钟合计 {sum(float(x['wall_s']) for x in host):.2f} 秒。以 /usr/bin/time 分阶段采样，含 Python 启动与日志写入，可能与旧版回归争用宿主资源。未含构建、基线、独立复核、制图和打包。RSS 为各进程峰值。{reftext}

从本批次目录运行以下命令。复现脚本先核对源码，再新建同级批次。保留 sys-exp 与 moe-pim-research 的原目录关系、虚拟环境、历史数据、原动态库、AttAcc 和 LLMSimulator 构建、Ramulator Git 历史与 ext 依赖。需 Bash、g++ C++20、CMake、GNU time、pdftoppm 和现有 Python 依赖。仅复制报告目录不足以重建环境。

```bash
sha256sum --quiet -c artifact_checksums.sha256
bash reproduce.sh
```

## 16　限制、失败记录与剩余缺口

{debug}

当前证据只覆盖小型逻辑切片和特定序列。ATT 采用保守的批次窗口，EXP 固定提交顺序可能对不同 ECG 产生偏置。版本模型核验因果与顺序，不存储全部权重或 KV 内容。未覆盖原生写确认、同 Bank 的异类主机直访、真实长期带宽、异构容量或物理功耗。[更新后的缺口](missing_parameters_updated.csv) 保留这些限制。

## 17　1B 建模准入

建议保留本轮接口和候选映射供后续研究复核。若要推进物理可信度，研究者需确认封装与地址交织、CA/DQ/TSV 共享范围、局部列口与写提交协议。若要推断驻留与正式性能，另需各 Die 可用容量、实际 PU/ECG 预算、GPU 与外链标定、独立的 Prefill/Decode 路由与部署资料。4:2:2 仅为测试配置，未选择最优比例。未执行 1B、额外系统优化或 Hetero-PIM-Base-v1 冻结。

## 18　分级准入

{gt}

L0–L3 保留前期通过范围。L4 的证据来自原计算后端、实际 DRAM 行状态和受限端口反馈。L5 的证据来自假设栈上的唯一状态、仲裁、隔离与持续性。两者都缺目标硬件签核，不能将模拟通过提升为物理验收。

## 图表索引

{fig_index}
''')

