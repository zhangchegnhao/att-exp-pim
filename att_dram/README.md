# ATT-EXP-00 · Att-DRAM 功能验证

从 moe-pim-research 根目录运行。沿用项目 .venv 中的 Python 3.10、CPU PyTorch、PyYAML、NumPy、Matplotlib 和标准库 unittest。无需启动模拟器或安装 pytest。

```bash
.venv/bin/python -B -m att_dram.experiments.run_att_exp_00
```

该命令只发现 att_dram/tests，随后执行数值实验、回读七份 CSV、绘图、生成中文报告并核对原目录内容。输出到 att_dram/results/ATT-EXP-00/ 下新的 UTC 微秒时间戳目录。返回码 0 表示所有检查通过。manifest.json 中含所用命令、Git 基线、源码及产物哈希、种子、环境和参数快照。原项目的 experiments/common.py 仅提供新建目录和 CSV/JSON 写出函数。-B 避免写回公共目录字节码。每次完整运行都会只读扫描原目录两次，包括被 Git 忽略的实验数据。

只跑定向测试可使用以下命令。

```bash
.venv/bin/python -B -m unittest discover -s att_dram/tests -v
```

## 接口

- 配置位于 [functional_validation.yaml](configs/functional_validation.yaml)。可复制后用 --config 指定另一份完整 YAML。修改 random_per_seed 可增减抽样量。完整报告需要保留基础三种 Attention、两种精度、极端分布、归约对照及长度扫描。单元测试始终使用仓库默认夹具。
- [reference](functional/reference.py) 接收 CPU FP16 的 Q[B,Hq,D]、K/V[B,Hkv,L,D] 和可选 bool 有效掩码 [B,L]，返回 [B,Hq,D]。全 Mask 时为零。
- [KVCache](functional/kv_layout.py) 的 append 支持任意长度增量。address 返回逻辑 PCH、BG、Bank、槽位和 K/V 各自以元素为单位的偏移。Batch 独立寻址。decode 可无损回读。读取半满 Tile 不触发写回。
- [attention](functional/attention.py) 接收 Q 和 Cache，返回输出、逻辑计数及可选的归约路径对照。Spatial 的 segments 表示并行 Head 数，未用槽位屏蔽。Temporal 按 max_active 分批。FP16 默认同舍入，round_sum 关闭时分母改用 FP32 指数。SMU 和 SRNU 按各自 Lane 宽度对 Feature 分组，向量化计算独立的块和组。
- numerical_error.csv 用 case 关联 functional_validation.csv。按 batch_id、head、reference 分行。hierarchical_reduction.csv 中 pch 包含必要时的跨 PCH 最终合并。bank / bg 表示从该层开始顺序收尾。pu_operation_count.csv 的有效字节剔除无效位置和字对齐空位，整空字不计读取。
- 只用于功能与精度回归。无周期、真实 HBM3 物理组织、性能、面积或能耗推断。不包含 MLA。

[文件级计划](PLAN.md)
