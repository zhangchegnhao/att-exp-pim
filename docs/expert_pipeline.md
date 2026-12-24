# 单 Expert 的 Bank-local PU 数据流与周期验证

2026 年 12 月 15 日 · Qwen3-30B-A3B · 单 Token、单 Expert、一个四 Bank 逻辑组

**默认 Layout B 完成于第 18,604 周期，逐项符合理论时间表。** 在同样的输入和输出端点下，Layout A 需 18,594 周期。B 让物理载荷下降 70.31%，默认延迟却略高。决定两者先后的是最后一次通信的粒度、归约吞吐和可用带宽。单看通信字节无法选出更快的布局。

本次记录位于 [20261215T091814440892512Z](../results/expert_microbench/20261215T091814440892512Z/)。目录名为 UTC 时间。以下周期均为确定性事件模拟值，实际 HBM3-PIM 硬件性能仍待验证。重复配置用于交叉检查，不构成独立统计样本。

| 验收项 | 状态 | 证据 |
|---|---|---|
| 环境复用、配置、两种布局与事件引擎 | PASS | [配置快照](../results/expert_microbench/20261215T091814440892512Z/expert_pu.yaml) · [源码校验](../results/expert_microbench/20261215T091814440892512Z/integrity.log) |
| 元素依赖、互斥、背压、尾块与死锁检测 | PASS | [36 项 unittest](../results/expert_microbench/20261215T091814440892512Z/unittest.log) |
| 数值验证 | PASS | [原功能程序的四组对照](../results/expert_microbench/20261215T091814440892512Z/numerical.json)及小模型混合精度轨迹重放 |
| 理论周期、资源利用率、Buffer 生命周期 | PASS | [默认摘要](../results/expert_microbench/20261215T091814440892512Z/single_expert/summary.json) · [事件](../results/expert_microbench/20261215T091814440892512Z/single_expert/event_trace.csv) · [缓冲](../results/expert_microbench/20261215T091814440892512Z/single_expert/buffer_trace.csv) · [通信](../results/expert_microbench/20261215T091814440892512Z/single_expert/communication_trace.csv) |
| E0–E5，含 E5 两个布局 | PASS | [7 条消融结果](../results/expert_microbench/20261215T091814440892512Z/ablation/ablation_results.csv) · [完整配置](../results/expert_microbench/20261215T091814440892512Z/ablation/summary.json) |
| S1–S6 以及补充压力对照 | PASS | [80 条运行记录](../results/expert_microbench/20261215T091814440892512Z/sensitivity/summary.json) · [输出审计](../results/expert_microbench/20261215T091814440892512Z/checks.log) |
| 12 张英文图、中文报告与复现入口 | PASS | [图表目录](../results/expert_microbench/20261215T091814440892512Z/figures/) · [运行脚本](../scripts/run_expert.sh) |
| 初次背压断言 | FAIL，已修正并回归通过 | [开发日志](../logs/expert_review.log)中的 II=64 断言把 FAU 排队当成 MAC 停顿，详见第 6 节 |
| 旧环境的 pytest 入口 | BLOCKED | 本机缺少 pytest，本阶段全程使用 unittest，未安装依赖 |
| 真实命令时序、物理地址落位、RTL、系统级推理 | NOT IMPLEMENTED | 超出本阶段范围，第 8、9 节列出边界和接口 |

## 1. Architecture · 计算结构和权重布局

[现有模型配置](../configs/qwen3_30b_a3b.yaml)记录 H=2048、I=768、48 层、每层 128 个专家、Top-K=8，官方精度为 BF16。本实验只处理一个被选中专家的一次 SwiGLU 前向。FP16 权重和激活、FP32 累加与最终输出均为本研究假设。未下载权重，未触发路由、GPU、Attention 或跨 Die 调度。

四个 Bank 各自配备一组 64 Lane MAC、一个标量 SiLU、一个标量 MUL、独立权重供给接口、输入和激活临时区、Z 区、输出槽及 BG 接口。三个 GEMV 互斥复用 MAC。共享 BG 总线执行广播、归约输入传输和最终收集。A 额外使用靠近 Bank 0 的 BG 归约器和一个接收区。

| 每 Bank 持有的数据 | A，按 Down 列切分 | B，按 Down 行切分 |
|---|---|---|
| 输入 x 和 Gate、Up 权重 | 2048，两个 192×2048 | 同左 |
| 本地 Z | 192 元素 | 192 元素 |
| Down 权重 | 2048×192 | 512×768 |
| Down 输入 | 本地 Z | 拼接后完整 768 元素 |
| Down 产物 | 2048 个 FP32 部分和 | 512 个 FP32 最终值 |
| 跨 Bank 工作 | 3 路部分和送至根端并累加 | 各 Bank 广播本地 Z |
| 终点 | Bank 0 将归约结果送至端点 −1 | 四个 Bank 的分片送至端点 −1 |

编号 b 的 Gate、Up 对应全局行区间 `[192b,192(b+1))`，A 的 Down 列沿用该区间，B 的 Down 行为 `[512b,512(b+1))`。输入在四个 Bank 预加载，默认传输计零。关闭预加载时，端点 −1 广播 4,096 B，四份逻辑交付共 16,384 B，用时 266 周期。输出端点始终可接收完整的 8,192 B，未对外部队列施加背压。

## 2. Dataflow · 依赖与生命周期

每个本地 Tile 顺序发射 Gate 点积和同位置的 Up 点积。Gate 完成后，SiLU 有空闲发射槽就可消费该元素。只有相同下标的 SiLU 与 Up 都已完成，MUL 才能生成 Z。下一个 Gate Tile 无须等待上一个 Tile 的 MUL 结束。串行模式按 Tile 等齐 Gate 后发射 SiLU，等齐 SiLU 后计算 Up，等齐 Up 后发射 MUL，下一 Tile 等 MUL 全部结束。E0 的 Tile 覆盖整段本地向量。

B 按 Bank 编号拼接 Z，通信时同一组内各 Bank 对应的所有 Tile 均须就绪。不同 Bank 可以独立推进到下一 Tile。分组就绪时预留所有远端片段，事务结束时提交。B 的 Down 等到完整 Z 已提交，A 在本地 Z 齐备后即可启动 Down。尾块按实际行数计算。输出按逻辑行号写回，四方收集会等待同编号输出 Tile 全部完成。

| B 默认存储 | 预算 B/Bank | 实际占用峰值 B | 含预留峰值 B | 预留、消费和释放 |
|---|---:|---:|---:|---|
| Input | 4096 | 4096 | 4096 | 初始占用，最后一个 Up 结束时释放 |
| Activation Temp | 64 | 32 | 32 | Gate 发射前预留，SiLU 接收时原位换成结果预留，MUL 发射时释放操作数 |
| Z | 1536 | 1536 | 1536 | MUL 发射和 Gather 排队前预留，最后一个 Down 点积完成时释放 |
| Output 0 | 512 | 512 | 512 | 首行发射前预留整块，每行完成提交 4 B，发送结束释放 |
| Output 1 | 512 | 512 | 512 | 与上槽交替，发送期间禁止覆盖 |

总预算 6,720 B/Bank。各列峰值不一定同时出现。默认 SiLU 已完成结果峰值 32 B。异步 Up 优先直接送给 MUL，无法发射时写入临时区，临时区满则在一个 MAC 结果锁存器中保留并阻塞后继点积。该锁存器、权重寄存器、MAC 累加器、FAU 内部寄存器与额外通信 FIFO 均不计入上述预算。32 B 可行依赖于旁路和锁存行为。串行模式把 Up 写回临时区。

缓冲轨迹的 `allocated_bytes = occupied_bytes + reserved_bytes`。预留占用容量但尚不可读。每次变化均检查非负和容量上界，分配峰值与已提交峰值独立累计。每个槽阻塞 MAC 的时间单列在摘要中。默认两个输出槽分别服务 Tile 0/2、1/3。首槽在 12,316 预留，13,852 写满，至 13,996 才释放。所有存储在退出时归零。

![默认运行的激活缓冲轨迹](../results/expert_microbench/20261215T091814440892512Z/figures/06_activation_occupancy.png)

## 3. Cycle-level Model · 时间、仲裁和统计

- 时间区间为 `[start, end)`，结果在 end 可用。堆按周期和递增序号排序。同周期按入队顺序执行完成及唤醒回调，再统计刚过去的等待，进行总线仲裁，最后按 Bank 编号依次尝试 MUL、SiLU、Up 暂存和 MAC 发射。零时长事务会在同周期再次处理。事件队列为空但仍有输出未交付或事务未完成时抛出 Deadlock。
- 每个 Bank 的权重接口独立。峰值 P 为 Lane 数乘每 Lane 每周期 MAC 数，有效速率 R 为 P 与向下取整的每周期权重元素数的较小值。点积需要 `ceil(length/R)` 周期，不跨点积填补空闲 Lane。带宽损失为相对 `ceil(length/P)` 的增量，已含在 MAC 忙时内。权重供给与计算按连续流重叠，没有额外首字延迟。
- SiLU 默认延迟 12、II 4，MUL 延迟 4、II 1。各单元独立记录下次发射时间，完成回调与 II 解耦。FAU 利用率为各实体有在途任务的区间并集之和除以实体数与端到端周期的乘积。它反映活动时间，不能直接推算发射饱和度、面积或能耗。FAU 等待按就绪至发射的元素周期累加。
- 总线从等待队列选最早可执行的事务，归约接收区被占用时允许后续可行事务通过。每事务耗时为 `setup + sender_count × arbitration + ceil(payload/BW)`，默认 8、2、16 B/周期。事务整体独占总线，合并打包后取整，发送方列表描述一次集合操作。广播只付一次物理数据量，逻辑字节按远端接收份数计，参与列表中的本 Bank 不重复收取。预加载不产生输入事务。
- A 每 128 行从另外三个 Bank 各收 512 B，先将 1,536 B 放在根端 BG 暂存区，方可释放远端槽。根槽继续持有自己的部分和。BG 有 64 个 FP32 加法器，假设每个每周期发射一次，延迟 1 周期。依次累加 N−1 个向量，每轮等待上一轮结束，耗时 `(N−1) × (ceil(rows/adders)−1+latency)`。每 Tile 384 次加法用 6 周期，整组 6,144 次加法用 96 周期。归约后原位复用根槽，发完才释放。暂存区独立计入组预算，未额外收费根端本地读写。
- 默认 MAC 与总线独立，Z 的本地写入和远端提交具有理想端口。受限模式中任一 MAC 正忙则 BG 等待，有待发或在途事务则阻止全部新点积，FAU 可继续。这是保守的全组共享通路对照，不能证明单端口 SRAM 足够。阶段式 Down 消除了本次前向中远端写入与 Down 读取同时发生的情况，仍须验证真实端口上本地写、广播读和接收写的竞争。
- 端到端周期 T 从周期 0 到最后一个输出事务结束。MAC 忙率为各 Bank 忙时之和除以 NT，算术利用率为有效 MAC 数除以 NTP。依赖、共享通路和缓冲等待按 Bank 累加，不含初始偏移、等待输入及最后一行之后的空闲。多种原因并存时先记尚未释放的 Up 锁存器，再记共享限制，再检查下一个点积的依赖或空间。最大单 Bank 输出等待无需等于全局延迟增量。
- 通信忙时是所有不重叠总线事务的周期总和，归约加法另计。每次另外运行一个总线事务时长为零的同配置实例，保留同步、归约和调度规则。**暴露通信周期 = T − T零总线**。这是改变总线成本后的总延迟差，已包括随之变化的排队和背压，不能再与所有停顿相加。所有指标由事件或资源状态统计，理论列单独给出。

## 4. Validation · 理论回归

单 Expert 的 4,718,592 个参数各读一次，实际 9,437,184 B，即 9 MiB。四个 Bank 共 4,718,592 次 MAC，每 Bank 1,179,648 次、2.25 MiB。B 每 Bank 192 个中间元素、12 个本地 Tile、512 行输出。下表时间单位均为周期。

| 默认 B 的检查点 | 理论 | 模拟 |
|---|---:|---:|
| Gate 点积 / Gate Tile / Up Tile | 32 / 512 / 512 | 32 / 512 / 512 |
| Gate / Up / Down 忙时，每 Bank | 6144 / 6144 / 6144 | 6144 / 6144 / 6144 |
| 理想 GEMV 合计，每 Bank | 18432 | 18432 |
| 最后 Up 完成 | 12288 | 12288 |
| 最后本地 Z 完成 | 12292 | 12292 |
| 完整 Z 到达 | 12316 | 12316 |
| 最后 Down 完成 | 18460 | 18460 |
| 最后输出到达 | 18604 | 18604 |

| 首块事件 | 理论与轨迹一致的区间 | 对应 FAU | 理论与轨迹一致的区间 |
|---|---|---|---|
| Gate 0 | [0,32) | SiLU 0 | [32,44) |
| Gate 1 | [32,64) | SiLU 1 | [64,76) |
| Gate 15 | [480,512) | SiLU 15 | [512,524) |
| Up 0 | [512,544) | MUL 0 | [544,548) |
| Up 15 | [992,1024) | MUL 15 | [1024,1028) |
| 下一 Gate Tile | [1024,1536) | 首块 Gather | [1028,1052) |

![首个 Tile](../results/expert_microbench/20261215T091814440892512Z/figures/02_first_tile.png)
![完整流水线](../results/expert_microbench/20261215T091814440892512Z/figures/01_pipeline.png)

默认 12 次 Gather 各 24 周期，4 次输出各 144 周期，合计忙 864 周期。零总线运行 18,436 周期，实际只暴露 168 周期。关键路径可复核为 12,288 + 4 + 24 + 6,144 + 144。MAC 忙率与算术利用率均为 99.0755%，忙时 Lane 利用率 100%。SiLU、MUL、合并 FAU、BG 活动率分别为 12.38%、4.13%、8.26%、4.64%。四 Bank 依赖等待共 112 Bank 周期，缓冲停顿为 0。[延迟拆分图](../results/expert_microbench/20261215T091814440892512Z/figures/03_latency_breakdown.png)分开呈现 MAC 工作与尾部。

**数值与时间分别验证。** 固定种子 20261215，复用 CPU PyTorch 随机权重。原功能程序的 FP32 A/B 最大绝对误差为 5.3644×10⁻⁷ / 0，FP16 为 1.2207×10⁻⁴ / 0。unittest 的 FP32 相对、绝对容差为 2×10⁻⁵、2×10⁻⁴，FP16 均为 0.02。原 FP16 函数会把最终 y 转回 FP16，且 SiLU 到 MUL 之间没有单独舍入。因此另用 H=16、I=20、3 Lane、3 行 Tile 的小模型，按 MAC 轨迹行列重放 FP16 中间结果和 FP32 终点，核验两个布局的输出。未做全尺寸混合精度逐位等价证明。

36 项测试全部通过。小模型逐坐标计数，检查每个矩阵元素恰读一次，并还原每个全局输出位置的交付次数。其他用例覆盖非整分尾块、分组尾数、多 SiLU、发送期间槽所有权、慢链路、非零偏移、共享路径、无在途遗留与无效配置。30 B 容不下 16 个 FP16 Gate 结果，无法开始对应 Up，死锁测试按预期捕获该情况。正式 88 次运行及零总线对照均完成。

## 5. Ablation Study · 逐项消融

所有实验用相同权重、精度、带宽和 PU 数。E0、E1 给完整双向量 768 B 临时空间。E2 起为 64 B。E0–E3 仅启用一个输出槽。E4、E5 均为双槽、异步 FAU 和本地 Tile 融合。E5 的 B 重复 E4 便于直接对照，A 不需要 Gather。所有行权重读取都是 9 MiB，忙率与算术利用率在该组恰好相同。

| 方案 | 周期 | 相对 E0 | 相对 E1 | MAC 忙率 / 算术利用率 | FAU 活动率 | BG 忙 / 暴露周期 | 缓冲停顿，Bank 周期 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 整向量串行 | 20091 | 1.0000× | 0.9519× | 91.74% | 2.42% | 688 / 688 | 1728 |
| E1 异步 FAU | 19124 | 1.0506× | 1.0000× | 96.38% | 8.03% | 688 / 688 | 1728 |
| E2 融合 | 19124 | 1.0506× | 1.0000× | 96.38% | 8.03% | 688 / 688 | 1728 |
| E3 逐块 Gather | 19036 | 1.0554× | 1.0046× | 96.83% | 8.07% | 864 / 600 | 1728 |
| E4 输出双槽 | 18604 | 1.0799× | 1.0280× | 99.08% | 8.26% | 864 / 168 | 0 |
| E5 A | 18594 | 1.0805× | 1.0285× | 99.13% | 8.26% | 2432 / 152 | 0 |
| E5 B | 18604 | 1.0799× | 1.0280× | 99.08% | 8.26% | 864 / 168 | 0 |

| 方案 | 激活峰值 B/Bank | 预算 B/Bank | 含 BG 暂存的组预算 B | 总逻辑 / 物理 KiB |
|---|---:|---:|---:|---:|
| E0 | 768 | 6912 | 27648 | 12.5 / 9.5 |
| E1 | 384 | 6912 | 27648 | 12.5 / 9.5 |
| E2、E3 | 32 | 6208 | 24832 | 12.5 / 9.5 |
| E4、E5 B | 32 | 6720 | 26880 | 12.5 / 9.5 |
| E5 A | 32 | 5568 | 23808 | 32 / 32 |

E1 以相同的 FAU 延迟和 II 消去 967 周期。E2 再把实际峰值降至 E1 的 1/12，周期不变。E3 多用 176 个总线周期，却通过重叠省了 88 个端到端周期，约 0.46%。E4 多用 512 B/Bank，省去前三次输出各 144 周期等待，共 432 周期。相对已有合理异步执行的 E1，E4 仅加速 1.0280×。见[延迟图](../results/expert_microbench/20261215T091814440892512Z/figures/04_ablation.png)与[峰值和预算图](../results/expert_microbench/20261215T091814440892512Z/figures/07_buffer_peaks.png)。

### E5 的终点与尾部

| 分项 | A | B |
|---|---:|---:|
| 输入广播 B | 0 | 0 |
| 中间逻辑 B | 24576 | 4608 |
| Gather 广播载荷 B | 0 | 1536 |
| 归约输入 B | 24576 | 0 |
| 最终输出 B | 8192 | 8192 |
| 总物理载荷 B | 32768 | 9728 |
| BG 活动率 | 13.08% | 4.64% |
| 每 Bank 的 Z 容量 B | 384 | 1536 |
| BG 额外暂存 B | 1536 | 0 |

A 在周期 18,436 完成 Down。最后 128 行从 18,436 至 18,546 收部分和，归约到 18,552，再发送 512 B 至 18,594。B 晚 24 周期启动 Down，最后四方合计发送 2,048 B 用 144 周期。因此 B 多用 24 + 144 − (110 + 6 + 42) = 10 周期。**在此算例中，减少传输量没有保证更低延迟。**

控制每次最终收集载荷为 512 B，B 改为每 Bank 32 行，保留原槽容量。实跑 B_output32 为 18,508 周期，比 A 少 86 周期，总线忙时则从 B 默认的 864 增至 1,056 周期。此对照统一了终点载荷，发送者数和每 Bank 行数仍有差别。A 的加法器减到 1 个后用时 20,916 周期，BG 降到 4 B/周期时 A/B 分别为 23,022 / 19,012。低带宽或低归约吞吐下，B 的优势才明显。A 的本地 Z 更小，计入暂存后组预算仍少 3,072 B。只运行单例 `--layout A` 会保留 YAML 中较大的 Z 预算，E5 按本地需求缩至 384 B。

![布局流量](../results/expert_microbench/20261215T091814440892512Z/figures/05_layout_traffic.png)

## 6. Sensitivity Study · 有限扫描

S1–S5 从 E4 出发分别改变指定参数，除下述容量联动外保持其他参数固定。S6 另含有针对性的组合对照。所有扫描均通过同一事件引擎，未取跨维度全笛卡尔积。

### S1 · 权重供给决定 Lane 饱和点

[20 种组合](../results/expert_microbench/20261215T091814440892512Z/sensitivity/mac_bandwidth_sensitivity.csv)的端到端周期如下。表头为每 Bank 的有效权重带宽，单位 B/周期。

| 物理 Lane | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|
| 8 | 147628 | 147628 | 147628 | 147628 |
| 16 | 147628 | 73900 | 73900 | 73900 |
| 32 | 147628 | 73900 | 37036 | 37036 |
| 64 | 147628 | 73900 | 37036 | 18604 |
| 128 | 147628 | 73900 | 37036 | 18604 |

FP16 下四列分别饱和于 8、16、32、64 Lane。每 Bank 64 B/周期时，32 与 64 Lane 都要 37,036 周期。后者的 MAC 忙率 99.54%，物理算术利用率仅 49.77%，一半的运算槽在忙时无权重可用。默认 128 B/周期把 Lane 从 64 加到 128 同样无加速，算术利用率降至 49.54%。这里的浪费指运算机会，无法据此换算功耗。

![MAC 与带宽](../results/expert_microbench/20261215T091814440892512Z/figures/08_mac_bandwidth.png)

### S2 · 标量 SiLU 的吞吐与延迟

[24 种 FAU 配置](../results/expert_microbench/20261215T091814440892512Z/sensitivity/fau_sensitivity.csv)中，延迟 4、12、32、64 配 II 1、4、8、16、32 的 20 种组合均为 18,604 周期，FAU 排队为零。固定 II=64 时，前 3 种延迟仍为 18,604，延迟 64 时为 18,636。四组 II=64 的排队量均为 184,320 元素周期。

Gate 突发期间每 32 周期到一个元素，与 Up 交替后的长期平均间隔为 64 周期。II=32 可无排队匹配突发，II=64 是本次测得的最低可维持平均速率的发射能力，延迟不超过 32 时尾部也能隐藏。延迟和 II 同为 64 时，最后一个 SiLU 在第 12,320 周期才完成，最后 MUL 在 12,324 结束。临时区 32 B 与 64 B 均无 MAC 背压。开发期失败的断言预期此处必有背压，轨迹表明只出现排队和最后的依赖等待。保持调度器逻辑，分别验证排队与更慢的 II=96 压力点。MUL 固定为延迟 4、II 1，尚未确定其最低吞吐。

[FAU 总周期与排队热图](../results/expert_microbench/20261215T091814440892512Z/figures/09_fau.png)

### S3 · 本地 Tile 大小

为避免把容量死锁误计为 Tile 的运行成本，临时区给两份 FP16 Tile，即每 Bank 4T B。下表来自[Tile 扫描](../results/expert_microbench/20261215T091814440892512Z/sensitivity/tile_size_sensitivity.csv)。各点 FAU 发射等待均为 0，启动开销含仲裁。

| T | 激活峰值 B | Gather 次数 | Gather 启动周期 | BG 忙周期 | 总周期 |
|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 48 | 768 | 1440 | 18598 |
| 8 | 16 | 24 | 384 | 1056 | 18600 |
| 16 | 32 | 12 | 192 | 864 | 18604 |
| 32 | 64 | 6 | 96 | 768 | 18612 |
| 64 | 128 | 3 | 48 | 720 | 18628 |
| 192 | 384 | 1 | 16 | 688 | 18692 |

T=4 最快，但相对 T=16 仅省 6 周期，多 36 笔事务。保留 T=16 作为低存储、较低启动成本的基准。若总线争用更重要，可优先评估 T=32 或合并通信。见[Tile 曲线](../results/expert_microbench/20261215T091814440892512Z/figures/10_tile_size.png)。

### S4 · BG 带宽

[五档 BG 带宽](../results/expert_microbench/20261215T091814440892512Z/sensitivity/communication_sensitivity.csv)下的 MAC 等待为四 Bank 之和。最后输出期间 MAC 已完成，所以该列不包含输出尾部。

| B/周期 | 总周期 | BG 忙周期 | 暴露周期 | MAC 等待，Bank 周期 |
|---:|---:|---:|---:|---:|
| 4 | 19012 | 2688 | 576 | 208 |
| 8 | 18740 | 1472 | 304 | 144 |
| 16 | 18604 | 864 | 168 | 112 |
| 32 | 18536 | 560 | 100 | 96 |
| 64 | 18502 | 408 | 66 | 88 |

4 B/周期仍能在 1,536 周期的下一块 Down 中隐藏之前的 528 周期输出。到 S6 的 1 B/周期，单次输出需 2,064 周期，超过计算间隔，两个槽也产生背压。

### S5 · Gather 粒度

[合并扫描](../results/expert_microbench/20261215T091814440892512Z/sensitivity/all_gather_granularity.csv)固定本地 T=16，仅改变一笔通信合并的块数。总物理载荷相同，早期事务与计算重叠，末笔完全暴露。

| 每笔 Tile | Gather 次数 | BG 忙周期 | 暴露周期 | 总周期 |
|---:|---:|---:|---:|---:|
| 1 | 12 | 864 | 168 | 18604 |
| 2 | 6 | 768 | 176 | 18612 |
| 3 | 4 | 736 | 184 | 18620 |
| 4 | 3 | 720 | 192 | 18628 |
| 6 | 2 | 704 | 208 | 18644 |
| 12 | 1 | 688 | 256 | 18692 |

最低单次延迟选择逐块发送。合并 2 块仅慢 8 周期，节省 96 个总线忙周期，在后续共享总线实验中值得保留。见[通信粒度图](../results/expert_microbench/20261215T091814440892512Z/figures/11_gather.png)。

### S6 · 执行偏移与缓冲压力

[启动偏移](../results/expert_microbench/20261215T091814440892512Z/sensitivity/bank_skew_sensitivity.csv)与[压力配置](../results/expert_microbench/20261215T091814440892512Z/sensitivity/buffer_pressure.csv)均为人工扰动。完整[压力事件](../results/expert_microbench/20261215T091814440892512Z/sensitivity/event_trace.csv)、[存储](../results/expert_microbench/20261215T091814440892512Z/sensitivity/buffer_trace.csv)和[通信](../results/expert_microbench/20261215T091814440892512Z/sensitivity/communication_trace.csv)按 experiment_id 区分。

| Bank 启动周期 | 首笔 Gather 发起 | 总周期 | MAC 等待，Bank 周期 |
|---|---:|---:|---:|
| 全 0 | 1028 | 18604 | 112 |
| 0 / 8 / 16 / 24 | 1052 | 18628 | 160 |
| 0 / 8 / 32 / 64 | 1092 | 18668 | 264 |
| 0 / 16 / 32 / 64 | 1092 | 18668 | 256 |

最晚启动相同的两组，总时间相同、累计等待不同。快 Bank 仍能发射下一块 Gate。通信等到最慢的 Bank 生成对应 Z 后才开始。偏移只应用于起点，后续每 Bank 的权重供给速率相同。

| 相对默认的改变 | 总周期 | 缓冲停顿，Bank 周期 | 观察 |
|---|---:|---:|---|
| 临时区 32 B | 18604 | 0 | 正好容纳一个 Tile |
| 仅一个输出槽 | 19036 | 1728 | 每 Bank 等 432 周期 |
| MAC 与 BG 共享通路 | 19300 | 0 | 暴露全部 864 个总线周期 |
| 共享通路并偏移 0/8/32/64 | 19364 | 0 | 两项约束均生效 |
| 串行 FAU，分块和双槽保留 | 19692 | 0 | 相比异步多 1088 周期 |
| 串行 FAU 并偏移 0/8/32/64 | 19756 | 0 | 同偏移异步为 18668 |
| SiLU 延迟 64、II 96、临时区 32 B | 24748 | 21632 | 临时区满，反压到 MAC |
| BG 1 B/周期 | 22228 | 4224 | 两个输出槽均忙，后继 Down 停顿 |
| 外部输入广播 | 18870 | 0 | 比预加载多 266 周期 |

压力轨迹未发现非法覆盖、资源重叠、负占用、超额预留或残留分配。主扫描未发生死锁。共享通路令默认延迟增加 696 周期，说明计算通信独立性值得在后续端口模型中复核。

![偏移与背压](../results/expert_microbench/20261215T091814440892512Z/figures/12_skew_pressure.png)

## 7. Research Findings · 设计选择

1. **布局应结合 BG 能力选择。** B 的中间逻辑流量降低 81.25%，中间物理载荷降低 93.75%，省去归约加法，却要复制 Z。默认 A 快 10 周期，收集载荷对齐或带宽受限时 B 更快。不能把结果概括为普遍的布局加速。
2. **默认权重供给只支撑 64 Lane。** 每 Bank 从 128 降至 64 B/周期几乎使延迟翻倍，影响远超默认逐块 Gather 的 88 周期收益。优先确定真实供给带宽，再决定物理规模。
3. **标量 FAU 足以支持本次工作负载。** 优先试验 SiLU II=32，延迟可放宽至 64 周期。II=64 需要吸收突发，且尾部更敏感。较大 II 能否减少面积需综合验证。
4. **融合的价值主要在存储。** 异步整向量与融合均为 19,124 周期，峰值从 384 B 降至 32 B。可评估将 64 B 缩至 32 B，保留对锁存器、旁路及停顿的验证。
5. **默认双槽比逐块 Gather 更影响时延。** 双槽省 432 周期。逐块发送只省 88 周期，同时增加总线活动。先测试更小输出分块和受限端口的组合，避免单凭独立总线模型选择硬件。

## 8. Limitations · 证据边界

未模拟 ACT、PRE、tRCD、tRP、tCCD、tFAW、刷新、行命中和请求队列，未完成实际 Row-level Weight Mapping。连续权重带宽、独立数据端口、BG 广播拓扑、控制延迟与 FP32 加法能力均为参数假设。模型没有字节级总线交织、真实仲裁公平性、接收端 FIFO 成本或端到端排队。单条集合事务在完成时统一交付。没有验证实际 Bank 内部供给或 HBM3 广播网络，没有 RTL、面积或功耗综合，没有多 Token、多 Expert、Streaming Down、Attention、GPU 和全模型实验。未将模拟周期换算为实际时间或硬件吞吐。

## 9. Next Step · AttAcc Ramulator 接口计划

1. 保留 [WeightInterface](../expert_sim/resources.py) 作为理想对照。将当前点积的 Bank、矩阵、全局行、列区间、字节宽度及最早发射周期封装为带唯一 ID 的请求。按实际事务粒度拆分，保存片段至原点积的关联。
2. 以本地 [HBM3PIMMap::apply](../third_party/attacc_simulator/ramulator2/src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp) 为准。它剥离事务偏移后从低到高提取 Co、Ro、Ba、BG、Ra、pCH、Ch。根据实际组织参数生成反向映射，逐地址回读核验目标 Bank、行边界与对齐。Rank 与物理 Die 的对应需另行确认。
3. 增加可拒绝的入队接口和完成回调。队列满时暂停发射并重试，成功入队只登记在途。完成回调按 ID 归还有效字节，按实际返回量释放 MAC 工作，防止与现有带宽延迟重复计费。记录排队、行冲突和断供时间。
4. 使用整数公共时间基准推进 PU 与 DRAM 时钟。返回时间映射到不早于实际完成的首个 PU 边沿，避免每次转换累积舍入。先用固定延迟后端回归小矩阵和零等待对照，再测试行命中与冲突。该计划尚未接入第三方源码。

## 复现与文件清单

使用项目里已有的 Python 虚拟环境、PyYAML、CPU PyTorch 和 Matplotlib。完整运行不需要网络、安装、重新编译或第三方模拟器进程。不要使用 Python 的优化选项关闭断言。

```bash
cd /home/ubuntu22/att-exp/moe-pim-research
scripts/run_expert.sh
```

每次生成唯一 UTC 子目录，先保存参数及源码摘要，测试与数值验证通过后才运行单例、消融、扫描、绘图和结果审计。任一步失败会停止。独立运行和检查本报告原始记录可使用以下命令。

```bash
cd /home/ubuntu22/att-exp/moe-pim-research
export MPLCONFIGDIR="$PWD/.venv/mpl-cache" MPLBACKEND=Agg PYTHONHASHSEED=0
P=.venv/bin/python
"$P" -m unittest discover -s tests -v
"$P" functional/expert_validation.py --seed 20261215
"$P" experiments/run_single_expert.py --config configs/expert_pu.yaml --layout A
"$P" experiments/run_single_expert.py --config configs/expert_pu.yaml --layout B
"$P" experiments/run_ablation.py
"$P" experiments/run_sensitivity.py
D=results/expert_microbench/20261215T091814440892512Z
sha256sum -c "$D/sources.sha256"
"$P" experiments/check_results.py "$D"
```

独立入口默认另建时间戳目录。手工使用 `--output` 时指定尚不存在的目录。单独重绘可复制记录至临时目录，仅操作副本。

```bash
R=$(mktemp -d)
cp -r "$D"/{single_expert,ablation,sensitivity} "$R/"
"$P" experiments/plot_results.py "$R"
"$P" experiments/check_results.py "$R"
```

| 变动 | 文件与用途 |
|---|---|
| 新增配置 | `configs/expert_pu.yaml` |
| 新增模拟器 | `expert_sim/__init__.py`、`config.py`、`mapping.py`、`resources.py`、`simulator.py`、`metrics.py`。流水线与调度放在 simulator.py |
| 新增运行入口 | `experiments/__init__.py`、`common.py`、`run_single_expert.py`、`run_ablation.py`、`run_sensitivity.py`、`plot_results.py`、`check_results.py` 及 `scripts/run_expert.sh` |
| 新增与修改测试 | 新增 `tests/test_expert_pipeline.py`，将 `tests/test_expert_validation.py` 的三项已有回归改为 unittest |
| 文档 | 新增 `docs/expert_pipeline.md`，更新 `README.md` 入口 |
| 开发记录 | `logs/unittest_expert_pipeline.log`、`logs/expert_review.log`、`logs/expert_regression_0916.log`，最终以本次目录内日志为准 |
| 实验产物 | [运行目录](../results/expert_microbench/20261215T091814440892512Z/)中有完整配置、sha256、日志、数值 JSON、三个子目录与 12 张 PNG。默认与消融全量写出轨迹，敏感性保存全量统计和 19 组偏移及压力轨迹 |

完整轨迹共 27 组，包含 163,356 条事件。事件 CSV 中元素编号为 Bank 内索引，权重行列为全局坐标，区间右端不含。Gather 的 tile_id 是合并组首块。通信端点 −1 表示外部，事件中的 BG 编号 −1 表示共享资源，缓冲中的 −1 表示组级暂存。每个子目录的 summary.json 记录有效配置与实验 ID。原始功能程序、以往基线结果和第三方源码均保留。
