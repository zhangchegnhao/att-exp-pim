# MoE HBM-PIM 研究基础环境

目录说明、运行方式和验收状态如下。第三方源码位于 third_party/，本地修改只放在本研究目录。仓库目前采用离线 Git 对象缓存中的官方仓库快照，记录见 docs/environment.md。

## 当前状态

| 项目 | 状态 |
|---|---|
| LLMSimulator C++ 编译及默认配置运行 | PASS |
| AttAcc 修改版 Ramulator 编译 | PASS |
| AttAcc Bank-level trace 与 Ramulator 小规模运行 | PASS |
| AttAcc 系统级示例 | PASS，GPT-175B 短序列示例 |
| Qwen3 模型参数文件 | PASS，来源快照无法在线复核 |
| Expert FP32/FP16 Layout A/B 数值验证 | PASS |
| Pytest | BLOCKED，环境没有 pytest，PyPI DNS 解析失败 |
| Qwen3 原生模拟 | NOT IMPLEMENTED |

## 运行

cd /home/ubuntu22/att-exp/moe-pim-research
scripts/setup_python.sh
.venv/bin/python functional/expert_validation.py
scripts/build_llmsimulator.sh -DFETCHCONTENT_FULLY_DISCONNECTED=ON
scripts/build_attacc.sh
scripts/run_baselines.sh

LLMSimulator 默认输入是 third_party/LLMSimulator/config.yaml 中的 DeepSeek V3。AttAcc 使用仓库 README 提供的 GPT-175B 模型枚举，输入长度 128，输出长度 2，Bank-level PIM。两者均不是 Qwen3 性能结果。scripts/run_baselines.sh 把各阶段日志写到 logs/。

Python 虚拟环境通过 .pth 引用本机已有 CPU PyTorch 软件包及系统 PyYAML，因为 PyPI 网络不可用。这种设置可在本机复现，不是可移植的依赖安装。版本见 logs/python_versions.txt。

## 单 Expert PU 周期级实验

[中文报告与复现说明](docs/expert_pipeline.md) · [已验证结果与图表](results/expert_microbench/20261215T091814440892512Z/) · [硬件假设](configs/expert_pu.yaml)

在工程根目录运行 `scripts/run_expert.sh` 即可离线执行 unittest、数值回归、单例、E0–E5、S1–S6、绘图和审计。每次写入新的结果目录。该阶段使用独立的单 Token 离散事件模型，尚未接入真实 DRAM 命令时序。上文的 pytest 状态保留为环境搭建记录。

## Expert PU V2 低资源实验

[中文报告](docs/expert_pu_v2.md) · [正式结果](results/expert_v2/20261215T123407850745847Z/) · [均衡候选](results/expert_v2/20261215T123407850745847Z/balanced.yaml) · [V1 源码归档](archives/expert_v1_20261215.tar.gz)

在工程根目录执行 `scripts/run_expert_v2.sh`。复用现有虚拟环境，每次生成独立批次。均衡候选保留私有输入，存储候选需要独立的高带宽广播和逐点积同步。容量结果未换算成实际面积。


---

# att-exp-pim