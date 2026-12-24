# 基础验证报告

日期：2026-12-15。PASS 代表本机实际执行。BLOCKED 代表缺少外部条件。NOT IMPLEMENTED 代表超出当前功能实现范围。

## 模拟器

- PASS：LLMSimulator 在 GCC 11.4、CMake 3.22.1、4 路并行下构建完成。官方默认 config.yaml 的 ./run ../config.yaml 运行完成。日志为 logs/build_llmsimulator.log 和 logs/llm_default.log。当前默认模型是 DeepSeek V3，不是 Qwen3。该默认配置关闭 Ramulator。
- PASS：AttAcc 专用 Ramulator 在 GCC 11.4、CMake 3.22.1 下编译完成。构建日志 logs/build_attacc.log。
- PASS：AttAcc bank trace generator 以 dhead=128、nhead=1、seqlen=128、dbyte=2 生成 153 行 trace。修改版 Ramulator 处理 153 条请求并报告 memory_system_cycles=273。日志 logs/attacc_trace.log 和 logs/attacc_bank_ramulator.log。
- PASS：AttAcc 系统级 bank 示例命令为 python main.py --system dgx-attacc --gpu A100a --ngpu 8 --model GPT-175B --lin 128 --lout 2 --batch 1 --pim bank，输出 36.98 tokens/s、27.04 ms。调用触发的内部 trace/Ramulator 工作流完成，命令日志位于 third_party/attacc_simulator/ramulator2/log/attacc_bank/。该模拟器的 GPU 数据是解析估计模型，不是本机 GPU 实测。
- BLOCKED：尝试从 GitHub 与 Hugging Face 联网访问时 DNS 解析失败。源码从本机缓存中的官方 origin 副本检出，不代表远端 HEAD 最新。Qwen 官方 config.json 没有在本次运行中下载。

## Qwen3 参数

configs/qwen3_30b_a3b.yaml 建立指定模型参数和 FP16/FP32 数值假设。在线官方参数核验 BLOCKED。与本机已有模型配置快照交叉检查了层数、hidden size、MoE intermediate size、head 数、KV head 数、专家数、Top-K 和 SiLU。缓存快照含 48 layers、2048 hidden、768 MoE intermediate、32/4 heads、128 experts、Top-K 8、SiLU。官方 config 不含用户请求表中的 total/active parameter count，因此 30.5B/3.3B 被作为研究输入记录，而不是声称来自 JSON 字段。官方配置 dtype 是 bfloat16，当前实验明确采用 FP16。

## 单 Expert 功能验证

命令：.venv/bin/python functional/expert_validation.py。固定 seed=20261215。权重使用 Xavier 尺度随机生成，FP16 计算按 FP32 累加并对中间激活舍入。结果在 results/expert_validation.json。两种布局与 Reference 的 allclose 均通过。

| 精度 | 布局 | 最大绝对误差 | 平均绝对误差 | 相对 L2 误差 | allclose |
|---|---|---:|---:|---:|---|
| FP32 | A | 5.3644e-7 | 8.9944e-8 | 1.9529e-7 | PASS |
| FP32 | B | 0 | 0 | 0 | PASS |
| FP16 | A | 1.2207e-4 | 1.2870e-7 | 6.2611e-6 | PASS |
| FP16 | B | 0 | 0 | 0 | PASS |

FP16 权重容量为 9 MiB，按 4 Bank 平均分配后为 2.25 MiB/Bank。中间维度为 192/Bank，Layout B 输出维度为 512/Bank。输入为 4 KiB，完整 Z 为 1.5 KiB。Layout A Reduction 的逻辑通信量按一个 Bank 接收另外三个 Bank 的 2048 元素 FP32 部分和计算，结果为 24 KiB。Layout B 逻辑远端接收量为 4.5 KiB。支持理想广播总线时有效发送载荷为 1.5 KiB。

理论 MAC 下界使用每 Bank 64 lanes、每 lane 每周期一次 MAC 且权重供给充足。Gate、Up、Down 均为 6144 cycles，总计 18432 cycles。这不是 HBM3 timing 仿真。

## 测试

- PASS：功能验证脚本完成 FP32/FP16 两种 layout 比较。
- BLOCKED：Pytest 尚未安装。python -m pytest -q 实际报错 No module named pytest。系统无 sudo，PyPI 无 DNS；tests/test_expert_validation.py 已编写但未由 pytest 执行。

## 尚未实现

- NOT IMPLEMENTED：LLMSimulator 原生 Qwen3 配置和运行。
- NOT IMPLEMENTED：Attention/Expert 分 Die、Expert-specific DRAM Die、FAU、Expert 权重物理布局、跨 Bank 通信和周期流水线。
- NOT IMPLEMENTED：Qwen3 模型权重、真实 routing trace 和大规模论文复现。
