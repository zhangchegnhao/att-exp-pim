# ATT-EXP-00 文件级执行计划

基线为 783f4c1。根目录 functional 只有 Expert 验证。LLMSimulator 的 attention.cpp 分配 Cache 并分派硬件执行，AttAcc 的 model.py 和 devices.py 构建层及估算开销，均未提供所需逐 Lane 数值路径。沿用 .venv、unittest 和 experiments/common.py 的无副作用 I/O 函数。只在 att_dram 下新增文件，不导入或运行 Expert 模型。

1. configs/functional_validation.yaml、functional/config.py 定义候选参数、扫描范围、种子和阈值，过滤不合法配置。
2. functional/reference.py 建立独立 FP64/FP32 Decode 基准。mapping.py、kv_layout.py 用物理块索引保存 K、V 和有效性，追加时对部分 Tile 旁路。
3. functional/pu.py 共享 Lane 树与 FP32 累加，实现三种不同的字分发方式并计数。softmax.py 只生成局部指数与分母。
4. functional/smu.py、srnu.py 和 attention.py 接通带 Head 身份的 Bank、BG、PCH 和跨 PCH 归约，保留顺序对照。
5. tests/test_*.py 独立验证寻址、增量可见性、Lane、状态及端到端误差。先运行定向测试，再运行完整矩阵。
6. experiments/cases.py、metrics.py、run_att_exp_00.py、report.py 负责分层采样、逐 Head 比较、批次管理、图表和中文报告。所有图回读实际 CSV。结果写入 results/ATT-EXP-00 的独立批次。
7. 检查产物完整性，重算原目录全部普通文件（不含 .git、.venv）的哈希并与创建前快照比对，给出下一阶段准入判断，到此停止。
