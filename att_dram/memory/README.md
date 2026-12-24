# ATT-EXP-02 · KV Layout

在仓库根目录运行以下命令。依赖现有 .venv、g++ C++20 和 third_party/attacc_simulator/ramulator2 的头文件及 libramulator.so。临时编译只读 IDRAM 校验器，不构建或运行 Expert。-B 避免在原目录写回字节码。

```bash
.venv/bin/python -B -m att_dram.experiments.run_att_exp_02
.venv/bin/python -B -m unittest att_dram.memory.test_memory -v
```

第一条命令完整运行，第二条只测内存约束。完整入口先做 SHA-256、读取原始 manifest、校准与功能回放，随后按独立工作负载分进程，单条序列的事件严格保序。每次生成新的 UTC 批次。可用 --config 指向 [配置](../configs/kv_layout_validation.yaml) 的副本。报告和校准要求保留指定的基准点。

- oracle.py 和 ramulator_check.cpp 从同一套 HBM3-PIM 实现提取时序、核验命令。timing.py 为受控 BG 调度器。命令时间为 DRAM tick，联合调度以 ps 对齐到 PU 整拍。
- layout.py 计算容量、逻辑与物理地址及其逆映射。joint.py 通过 ATT-EXP-01 的 Phase.bus 接口驱动有依赖的操作数请求。append.py 提供动态追加、部分 Tile 和带标签的 LRU。checks.py 引用 ATT-EXP-00 的固定输入、Golden 和权重路径。
- campaign.py、plots.py、report.py、verify.py 分别负责工作负载、回读原始数据绘图、报告和产物校验。raw 中 run 是扫描标识，同名工作负载需结合形状、布局、端口预算和策略读取。物理字节统计按 RD/WR 的 burst 计，logical_words 是 PU 的字请求数。peak_link_bw 是模型接口能力，微基准 sustained_bw 是独立实测模拟供数率，工作负载 effective_bw 依赖实际消费。
- 时间边界为 Bank-local QK、PV 及受控访问。所有组间汇总均为工作量。这里不运行 BG Softmax、SMU、SRNU 或 Expert 时序。模型无器件实测标定。报告中以 A–E 标识 Token Gather、完整列、整块转置、独立 Tile 转置和在线转置。
