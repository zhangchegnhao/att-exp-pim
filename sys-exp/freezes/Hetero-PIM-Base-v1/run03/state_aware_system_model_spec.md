# 严格阻塞状态感知时序模型

## 适用边界

Architecture B 的 SYS-EXP EventEngine 保持唯一全局时基。L1 逐事件后端和 L2 run02 快速桥继续使用同一套原生 PU、六个持久 Ramulator2 域与统一时钟。原 run02 的 70 项只适用于旧接口。本轮另外对照 K1 的 64 个页、3 个 Decode Context、7 个 EXP 行及其输出握手。L3 是针对串行、单信用、无并发和每次 VTB 排空的近似模型。完整批次没有运行逐命令后端。

每个 GPU 调用、完整页、Decode Context 或冷行只有一个全局事件，前驱为上一事件。时长由上一次 EventEngine 完成时刻和任务状态计算，以整数 ps 保留，向 EventEngine 传入有理数 ns。事件独占 serial 及相应设备。严格串行使不同资源之间也不能交叠。信用、共享线侧可用时刻、Bank 末行、刷新纪元、KV 长度和 VTB 脏状态在任务间传递。事件内部按资源分段记账，不再向另一条时间线发射事件。未实现并发仲裁预测。

## 时间与状态更新

1. GPU 使用原 v2 表的 unit_ns，四舍五入至 ps。空键仅来自 gpu_missing_shape_parameter_mapping.csv 中正有限的显式研究档位。每个卡点另外核对原始 operator 与 phase/shape 键。Mode A 不再按 GPU 内部访存重复产生 DRAM 命令。
2. 外部线侧对每个片收取 tCK × (setup + 17 × nBL × multiplier + completion + sync)。tCK 为 769 ps，nBL 为 2。单个 512 B 片分别用 B3 实体适配器验证，串行重复合并。三档约 5.202、10.403、20.806 GB/s 均属 SENSITIVITY_ONLY。链路共享资源以 manifest 为准。每片另计端点服务 50 拍，本地输入再计 RX 读取，向上对齐本地时钟。队列满时拒绝并重试。独立压力测试验证共享 GPU 和控制器阻塞。正式串行序列没有提前发射，因此无队列等待。
3. 每行按真实 E3 的 Stack、Slice、ECG 和槽访问四个 Bank。各矩阵每 Bank 786432 B，每槽 2304 行。每次 9437184 B，相当于 294912 个 32 B 返回。按每次 1000 ps 计聚合 L32 忙碌，另由校准集按 ECG 拟合去刷新后的供数及计算间隙。每组循环实际 M 行，每行更新末行与刷新纪元。MAC、流水线和普通 TX 确认已包含在拟合服务内。并行 Bank 等待和端口忙碌只作统计，不能再与总延迟相加。
4. Prefill 每页对原 8 个目标 Bank 的相应一个执行 512 次写，S0 忙碌为 512 × 4000 ps，再计 32 个窗口的拟合开销。每完整 4 页形成 32 个 token 的容量，目录在全请求页齐后可读。Decode 在 L=513…527 或 2049…2063 按历史长度追加一次。令 r=L mod 32，内部访问为 2048L 加 16384 B（r=1）或 (33−r)×1024 B（r=2…15），含 VTB 排空。该分段规则仅用于本轮页形状。以短长两组去刷新及 drain 的均值拟合访问字节斜率和固定项，再加校准集平均 drain。VTB 进入时须空，当前 1024 B 旁路，结束前写回。按映射的最后一组 V 页估计末行。原生样本逐项对照了总内部字节与命令返回数。
5. 记录被触及 Bank 的行和末次完成纪元。跨刷新后视为关闭，同纪元已开目标行减去 19 CK，冲突加 19 CK。以 5070 CK 间隔和 456 CK 刷新窗口，根据到达相位和去刷新服务估算经过的刷新次数，另处理到达刷新窗口的余量。估计 ACT、PRE 与 REF 并按 2、1、1 CK 汇总命令占用。REF 为活动域所有通道的维护统计。L3 概括了末行和刷新，未逐 Bank 重现全部开放行和空闲维护命令。
6. 正常接收时延已在原生训练样本中，TX 端口忙碌另列。延迟消费者测试每段多等 256 拍，EXP 只暴露末段，ATT 按两槽 16 轮估计暴露时间。压力只用于独立验证。原生 seed 测试在本地执行前对四个真实 Bank 发读，打开匹配行或相邻行，设置时间单列为外生刺激。完整批次无 seed，不使用留出样本的计时。

## 数据隔离和误差

validation_plan.yaml 保存工程目标。拟合只读 K1-00 和 K2-00 两个 fast_train 文件，哈希在 state_aware_fit.json。验证包括 K3-00、K5-00、K6-00 和追加的 K3-01、K4-00、K5-01、K3-02。K3-02 是同一六域实例上的 ATT 到 EXP 混合探针，含慢消费者和不同栈的物理位置，未运行中间 GPU 图。追加序列用于检验 15 步及状态继承。隔离按批次和输入记录划分，模型静态布局可重复。全部误差按绝对差除原生时间。资源加权绝对误差用绝对差之和除原生量之和，零分母只报绝对差。工程目标只约束时延，不能据此证明命令、芯片或真实系统的精度。

## 文件读取

- *_ordered.csv 无表头。前四列为 step、原图节点、层、类型。GPU 追加 v2 表零基行号和算子名，EXP 追加栈、片、ECG、槽、行数、专家，PAGE/ATT 追加栈、片、请求、长度、Context。
- *_intervals.csv.gz 含全量事件和资源区间。begin_ps 至 core_start_ps 包含入站、端点与对齐，core_start_ps 至 core_end_ps 为本地占用，随后至 finish_ps 为端点交付和出站。各拍的细分模板见 port_service_intervals.csv。ordinal 对 EXP 是行号，对 PAGE 是 4×块号+头号，对 ATT 是请求号。phase 单位 ps，bank_end 和 row_end 是代表性末位置。每个事件结束时信用与 VTB 均归零。GPU 行为空的硬件子字段不适用。
- baseline_resource_statistics_v3.csv 中 GPU、EXACT_LOOKUP、INTERPOLATED、SCAN、ATT、PAGE、EXP、wire、endpoint、align、credit_hold 均为 ps。带 _count 的字段是次数。endpoint 为不与核心重叠的独占服务，endpoint_port_busy_ps 另含原生服务内的接收写回。credit_hold、local_busy_ps、command_busy_ps 等与总账重叠。
- 对重复使用、待发队列、非空 VTB、不同页形状、并发和精确 Bank 冲突的研究必须退回 L1/L2 并重新验证。L3 拒绝不支持的状态，不会自动近似并发。不得据此启动 PIPE-EXP。
