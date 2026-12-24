# ATT-EXP-01 · Bank-local Attention PU

在 moe-pim-research 根目录运行。复用仓库 .venv 和 experiments.common。实验入口只加载本目录的测试，读取已有 ATT-EXP-00 记录，按其 manifest 重建固定输入。请保留 -B 以免在冻结目录中生成 Python 字节码。

```bash
.venv/bin/python -B -m att_dram.experiments.run_att_exp_01
.venv/bin/python -B -m unittest att_dram.microarchitecture.test_simulator -v
```

第一条命令完成全部实验，第二条仅做约束测试。完整运行需要原始 ATT-EXP-00 批次。配置见 [microarchitecture_validation.yaml](../configs/microarchitecture_validation.yaml)，可使用 --config 指定副本。校准 A 与正式报告按指定的基准几何设计，修改扫描值时需保留基准点。每次运行产生新的 results/ATT-EXP-01/UTC 时间戳目录。首尾对源代码、旧结果、日志和第三方目录进行只读哈希，完整性失败时不会签发通过的 manifest。

- model.py 定义时钟、端口、物理接口和容量。simulator.py 的 Phase 为单阶段事件调度器，measure 返回单 KV 组的多块工作量。块间、阶段间均采用已排空边界。给 Phase 传 trace 空列表即可保留每个事件，传 replay 则保留每次发射的行、Tile、偏移、Head、有效元素和部分累加寄存器编号。
- calibration.py 将发射向量交给原有 tree、accumulate、bg_softmax 和分层归约函数，按元素检查覆盖，再对比两级 Golden。test_simulator.py 检查端口、反馈、掩码、非整除维度与尾批。
- campaign.py 设计扫描并记录数据。resources.py 统计资源和无量纲代价。plots.py 和 report.py 仅读已写出的原始 CSV。verify.py 检查周期守恒、下界、样本、图像与配套表。
- 记录中的 F、T、S 分别代表 Fixed、Temporal、Spatial，后缀是配置的 R。g 是单 KV 组 Query 数。mode 是执行点，未固定最终芯片。speedup_temporal 的分母为本行周期，分子为同组同 R 的 Temporal 周期，Fixed 行参照当前对照集合最大 R 的 Temporal。对比不同硬件配置时请按相同 workload 分组。
- 该模型只描述 PU 的 QK 和 PV 服务时间及活动。未模拟完整 DRAM 命令、SMU 或归一化时序。无 PDK、综合面积和功耗数据。
