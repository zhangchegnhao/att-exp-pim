# 模拟器源码与后续入口

路径均以研究目录为根，文件名和类名来自本地提交检查。

## LLMSimulator

构建产物为 third_party/LLMSimulator/build/run。README 描述的输入是 YAML。当前 config.yaml 选择 deepseekV3，开启 decode_mode，并关闭 use_ramulator。

模型入口位于 src/model/model_config.h 的 ModelConfig 和命名静态配置。eval/test.cpp 读取 YAML model.model_name 并在分支中选择配置。Qwen3 需要新增与配置项相匹配的 ModelConfig，并在 eval/test.cpp 增加名称映射。字段至少要覆盖隐藏维度、层数、Attention head、专家数、SwiGLU 中间维度、Top-K 和词表。配置文件本身不能让当前二进制自动识别 Qwen3。

src/model/llm.cpp 按层创建 Embedding、Decoder、MoEDecoder 和 LmHead。MoE decoder 结构在 src/module/decoder.h 的 MoEDecoder 声明和 src/module/decoder.cpp 的构造路径。普通 Decoder 中 Attention 或 MultiLatentAttention 的选择、FeedForward2Way/FeedForward3Way 和专家 FFN 也在 decoder.cpp。 Attention 的配置和 GQA 维度需沿 module 与 hardware 实现继续核对，当前项目没有 Qwen3 GQA 专用建模验证。

GPU/PIM 设备放置和执行在 src/hardware、src/module、src/scheduler。DRAM 请求接口在 src/dram，改版 Ramulator 位于 src/dram/ramulator2。该子模块的 frontend/impl/PIM_controller.cpp 把 LLMSimulator 的 PIMCommandType 映射到命令类型，memory_system/impl/PIM_DRAM_system.cpp 注册 memory_system_cycles，dram_controller/impl/PIM_dram_controller.cpp 和 impl/scheduler/PIM_scheduler.cpp 分别处理控制器与调度。上层 config 的 use_ramulator 需要开启并选择对应设备执行路径，当前默认运行没有启用它。

后续研究入口建议：

- Qwen3：model/model_config.h、eval/test.cpp、module/decoder.cpp 及 Attention/GQA 模块。
- Attention 与 Expert 分 Die：system/hardware 的设备拓扑和调度抽象，并评估 DRAM Organization 资源层次。当前逻辑模型没有独立 Die 的资源和带宽对象。
- Expert 权重布局、Bank-local PU、FAU、融合与流水线：MoE Expert FFN 的模块组织，scheduler 的任务分配，PIM 命令请求与 Ramulator frontend/controller/DRAM timing。现有 PIM 请求定义不能直接代表新 FAU 命令。
- 跨 Bank 数据交换：当前通信模块的 AllReduce/通信模型和物理映射都要扩展。不能从 Rank 层级推断 Die，当前配置映射没有提供 HBM Die 物理实体。

## AttAcc 与专用 Ramulator

AttAcc Python 入口 main.py 接受模型枚举和系统参数。src/config.py 定义模型和设备枚举，src/model.py 建立模型配置，src/system.py 协调 GPU 与 PIM 模型，src/devices.py 调用 Ramulator 包装器，src/ramulator_wrapper.py 生成 YAML、调用 trace_gen 和 ramulator2，并解析 memory_system_cycles 和 PIM 命令计数。

GEMV/Attention trace 生成器为 ramulator2/trace_gen/gen_trace_attacc_bank.py。Bank 级配置 ramulator2/attacc_bank.yaml 选择 PIMLoadStoreTrace、HBM3-PIM、HBM3_8Gb_2R 和 16 channels。Ramulator 入口在 ramulator2/src/main.cpp 注册实现并读取配置。

Bank-level DRAM 实现位置：

- src/dram/impl/HBM3-PIM.cpp：HBM3PIM 定义 MACAB、MACSB、MACPB 等命令及命令时序约束。功耗约束由 nCCDAB、nCCDSB 等间隔表达。
- src/dram_controller/impl/hbm3_pim_controller.cpp：HBM3PIMController 接收并排入 PIM 请求。
- src/dram_controller/impl/scheduler/pim_scheduler.cpp：PIM scheduler。
- src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp：HBM3 PIM 地址映射。
- src/frontend/impl/memory_trace/pim_loadstore_trace.cpp：文本 trace 命令解析。
- src/memory_system/impl/PIM_DRAM_system.cpp：PIMDRAMSystem 统计周期及 MAC 请求。
- src/dram_controller/impl/plugin/hbm3_trace_recorder.cpp：记录每 channel 命令日志。

逻辑层级在 HBM3 代码中包含 channel、rank、bankgroup、bank 等。代码里的 rank 不等于物理 DRAM die。当前 AttAcc 模型把 PIM 命令和 HBM 资源层次用于 Bank、BG 或 buffer 类组织，并不提供 Attention Die 与 Expert Die 的独立物理资源对象。

为开展后续实验，可以从 trace generator 定义 Expert trace，再逐步扩展命令格式、Bank-local 专家计算、通信和 timing。实现 Die-level 物理解耦时，需明确组织、地址映射和控制器拥有的资源对象，不能把逻辑 Rank 直接当作 Die。

## 仿真语义

LLMSimulator 默认执行的结果来自系统级算子/通信性能估计，且默认关闭 use_ramulator。AttAcc Ramulator trace 示例实际逐条驱动 HBM3-PIM 命令，输出 memory_system_cycles 和命令计数。这些结果具有不同仿真层次，报告中分别保存。
