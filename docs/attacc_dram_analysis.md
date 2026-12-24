# AttAcc HBM3-PIM 底层校准

以本地 third_party/attacc_simulator/ramulator2 为根目录。原始入口、库、配置与第三方源码保持原样。实验目录的 dram_parameters.csv 给出单位、行号和运行时读取值，pim_command_semantics.csv 记录覆盖范围。native 下保留输入、独立配置、逐通道命令和原生 stdout。

## 组织和地址
attacc_bank.yaml 覆盖 HBM3_8Gb_2R 的通道数。src/dram/impl/HBM3-PIM.cpp 第 12–22、228–265 行定义了 16 Ch × 2 pCH × 2 Ra × 4 BG × 4 Ba，每 Bank 有 16384 行，每行 32 列。Rank 是逻辑层级，无法据此定位具体 DRAM Die。src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp 的 HBM3PIMMap::apply 先去掉 8 × 32 bit 的事务偏移，再按低位到高位切片。字节地址依次为 offset[4:0]、Co[9:5]、Ro[23:10]、Ba[25:24]、BG[27:26]、Ra[28]、pCH[29]、Ch[33:30]。模型有效行宽 1024 B。原示例中相邻的 0x0 与 0x1 会落到同一事务，不能按 Trace 行号推断有效覆盖。新实验按 32 B 递增。四个 PU 显式选择 Ch=pCH=Ra=BG=0，Ba=0…3。

## 原生命令
src/base/request.h 的 4/5/6 经 HBM3-PIM.cpp 第 136 行翻译为 MACAB/SB/PB。src/dram/lambdas/preq.h 第 41–142 行与 action.h 第 29–171 行共同确定选通范围。行关闭时用对应 ACT，行不符时用下表 PRE，再激活。以下按 trace_gen/gen_trace_attacc_bank.py 第 23、394 行的 FP16 约定计每 Bank 16 元素，代表访问的事务有效载荷。原生引擎无数值乘法器、独立内部传输记录或每 Lane 模型。

|命令|单次隐式参与|前置|同 BG 稳态间隔 tCK|等效 B/命令|
|---|---|---|---:|---:|
|MACAB|通道全部 64 Bank|ACTAB、PREA|6|2048|
|MACSB|两 pCH、两 Rank、四 BG 的相同 Ba，共 16|ACTSB、PRESB|6|512|
|MACPB|两 pCH 同 Ra/BG/Ba，共 2|ACTPB、PREPB|4|64|
|V3 本地取权重代理|一个指定 Bank|ACT、PRE、RD|4|32|

src/frontend/impl/memory_trace 中 PIMLoadStoreTrace 每 tick 尽量提交，失败则重试。src/dram_controller/impl/hbm3_pim_controller.cpp 第 102–178 行允许行列双发，只有 Read 进入 pending 并延迟回调。PIM 末命令发射即出队，src/main.cpp 等待前端结束且系统排空。MAC 关联访问、行状态和计算命令占用，三段延迟无法拆分，最后的算术完成时间 UNKNOWN。Mode A 使用原生排空时刻，禁止再追加一轮 MAC，也不据此推断内部传输带宽。PIM 调度器 pim_scheduler.cpp 优先就绪，保护行命中，回退 FCFS。屏障仍允许部分行命令提前，故实际检查 MAC 地址序列。ReqBuffer 默认 max_size=32，入队判断为 <=，可容纳 33 项，未暴露原生 YAML 深度旋钮。

## 时钟、时序和微基准
HBM3-PIM.cpp 第 297–359 行按 5200 MT/s 的 QDR 算出整数 769 ps，覆盖预设表末项。nRCDRD/RP/RAS/RC=19/19/45/63，nRTPL=8，nCCD S/L=2/4，nRRD S/L=2/4，nFAW=39，nBL=2，nCL=19。第 365–500 行分列各命令适用的限制。AllBankHBM3 每 5070 tCK 为两 pCH 发起 REFab，nRFC=456，前置检查涉及整通道关闭。NPC 使 AB/SB 的 nCCD 由 6 降至 4，对 PB 和 RD 无此加速。电功率及独立 PU 频率 UNKNOWN。

|实测用例|周期|解释|
|---|---:|---|
|官方 attacc_bank.trace|273|保持原生入口|
|M1，32 PB|144|首次 ACT=1，首 MAC=20，随后每 4 tCK|
|M2，8 完整行|1334|8 ACT、7 PRE|
|M3，自由 / 屏障|186 / 2004|相同 32 事务，2 / 32 次 ACT|
|M4，4 个 Ba 的 PB|528|128 条命令，包含第二 pCH，共 8 Bank|
|M4，32 条 AB 或 SB，默认 / NPC|206 / 144|各自覆盖不同数量的 Bank|
|M4，独立 RD 1 / 2 / 4 Bank|1355 / 2123 / 4148|每 Bank 256 事务，含末次返回|
|长 PB，关闭 / 开启刷新|8134 / 8624|末次差 490，含重开行开销|

原生按命令计命中、冷开或重开、行替换，计数互斥，隐式 Bank 不重复计命令。per_bank_completion_time 以显式 Ba 为键，其所有隐式同伴共享此终点。原生缺少逐项接受/返回和精确刷新阻塞记录，表中保留 UNKNOWN。M4 独立 RD 采用每 Bank 一路持续就绪地址，按轮转竞争一个通道命令槽。所有速率按有效 B / ns，GB/s 用十进制。

## Mode B 的边界
扩展位于 ramulator_bridge。用单 Bank RD 的前置、就绪和发射 API 表示一次本地 32 B 取数，返回沿用 nCL+nBL，假定结果定向送往本地 FIFO。保留同 BG 列间隔、行切换和刷新，可能显著限制潜在内部并行性。通道每拍最多发一条命令。此代理只为独立 PU 的条件性比较提供时序，内部原始带宽、真实返回通路及电路代价仍未知。
