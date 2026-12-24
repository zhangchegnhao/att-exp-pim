# 环境记录

## 主机

- 检查日期：2026-12-15
- 操作系统：Ubuntu 22.04.5 LTS，内核 6.8.0-149-generic，x86_64
- CPU：Intel Core i9-13900HX，24 核 / 32 逻辑 CPU
- 内存：15 GiB，检查时约 10 GiB 可用
- 交换空间：7.4 GiB
- 工作区磁盘：484 GiB，检查时 310 GiB 可用
- 权限：普通用户 ubuntu22，无 sudo
- GPU：没有 NVIDIA 设备节点
- GCC/G++：11.4.0；GCC/G++ 12.3.0 也已安装
- Clang/Clang++：14.0.0
- CMake：3.22.1；Make：4.3；Git：2.34.1；Python：3.10.12
- 编译并行度：4

## 网络和依赖

GitHub 与 Hugging Face 的域名解析均失败。系统级依赖未安装，避免需要 sudo 的改动。两个官方模拟器仓库由本机 /home/ubuntu22/sim/src 下已有 Git 副本检出到 third_party/，依赖子模块由已有 Git 对象检出。第三方仓库原始提交和子模块提交都保留。

Python 环境为本地 .venv。为复用现存缓存中的 CPU PyTorch 2.13.0、NumPy 2.2.6、Pandas 2.3.3、Matplotlib 3.10.9 和系统 PyYAML 5.4.1，在 venv 中增加本机路径引用。CUDA 不可用。Pytest 未预装，在线下载尝试未能取得包。因此 Pytest 测试文件已准备，但 pytest 命令目前无法运行。Python 依赖版本快照在 logs/python_versions.txt。

## 仓库版本与构建

| 仓库 | Git 提交 | 状态 |
|---|---|---|
| LLMSimulator | 419252761fbdb95b789778a02256d458a5537ec7 | PASS，CMake 配置、4 路编译、默认 config.yaml 执行 |
| LLMSimulator Ramulator 子模块 | b5262869b24790e5ec62d9d9974fca9bbb4f54e0 | PASS，官方 patch/ramulator2_pim.patch 已应用 |
| AttAcc | c60005143a6b492d7ef83231723386478b59a506 | PASS，官方脚本安装专用 Ramulator 文件并编译 |
| AttAcc Ramulator 子模块 | b7c70275f04126c647edb989270cc429776955d1 | PASS，Bank-level 流程 |
| 两边 argparse | v2.9 | 缓存仓库快照 |
| 两边 spdlog | v1.11.0 | 缓存仓库快照 |
| 两边 yaml-cpp | yaml-cpp-0.7.0 | AttAcc 构建复用了 LLMSimulator 本地已有源码快照 |

构建及运行日志：

- logs/build_llmsimulator.log
- logs/llm_default.log
- logs/build_attacc.log
- logs/attacc_trace.log
- logs/attacc_bank_ramulator.log
- logs/attacc_bank_system.log

LLMSimulator 默认配置选择 deepseekV3 和 use_ramulator: off。它是该模拟器端到端系统级解析模型的运行示例，不是 Ramulator 周期级结果。AttAcc 的 trace + Ramulator 示例会产生 memory_system_cycles，属于修改版 Ramulator 的周期级 DRAM/PIM 仿真。logs/attacc_bank_system.log 是更高层的性能模型输出，不能与前者等同。

## 复现实验命令

在仓库根目录执行：

    scripts/setup_python.sh
    .venv/bin/python functional/expert_validation.py
    scripts/build_llmsimulator.sh -DFETCHCONTENT_FULLY_DISCONNECTED=ON
    scripts/build_attacc.sh
    scripts/run_baselines.sh

独立重跑 AttAcc Bank trace：

    .venv/bin/python third_party/attacc_simulator/ramulator2/trace_gen/gen_trace_attacc_bank.py --dhead 128 --nhead 1 --seqlen 128 --dbyte 2 --output third_party/attacc_simulator/ramulator2/trace_gen/attacc_bank.trace
    (cd third_party/attacc_simulator/ramulator2 && ./ramulator2 -f attacc_bank.yaml)

CMake 依赖使用 FETCHCONTENT_FULLY_DISCONNECTED=ON，适配本机已有依赖源码。新机器首次克隆仍需联网，且需要获取相同 Git 提交。

## 未解决事项

- 官方 Qwen3 config.json 在线下载核验被 DNS 阻断。本地 YAML 依照任务参数建立，Qwen 配置结构另有本机缓存快照用于交叉核对，不能声称本次在线验证。
- Pytest 包缺失，python -m pytest 实际失败为 No module named pytest。
- 本机 venv 引用了工作区外已缓存软件包路径，目录迁移后需重新安装 Python 依赖。
- 本次未修改或实现模拟器中的 Qwen3 支持。
