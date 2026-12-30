# GPU–PIM 端点协议

本协议使用 00B-3 CommunicationAdapter。输入为 Stack 全局地址、消息标识、方向、长度及请求上下文。Bank 编号取地址右移 24 位，片内地址使用低 34 位。非对齐、越界、空洞、错误类型、方向错误和重复 UID 均拒绝。A 按普通地址寻址，跨 Bank 要求上层先拆分。B–E 用 Slice 锚点选择端点，实际 KV 页和 E3 权重地址由本地端口解析。F 一律拒绝。

|路径|传输与计费|数据通路|
|---|---|---|
|A|GPU 与 Normal 双向独立诊断|GPU.shared、栈基底、Channel 控制器与 CA、PC 的 DQ/TSV、目标 Slice|
|B|Prefill 每 token 2048 B，Decode 每 token 10240 B|同一外部预算，终点为 ATT staging。布局 D 页由 S0 本地写入|
|C|每个 Decode 请求每层 16384 B|反向外部预算，GPU 另做返回转换|
|D|每个冷专家行 4096 B|外部预算进入 EXP 端点，ECG 内广播走本地 fabric|
|E|每个冷专家行 8192 B|本地归集结束后反向占用外部预算|

每个物理片段最大 16384 B，偏移单调，载荷按 32 B 向上取整。参考头部独占一个 32 B burst，承载描述符索引、偏移、长度和控制标志，完整逻辑身份由侧表关联。具体位域、索引访问和控制 SRAM 待验证。按偏移消费到目标页或目标张量，最后一个片段 ACK 后整条消息可见。主机测试使用 32779 B 模式串比较分片和重组，不计作设备可用内存。功能回放把单请求单层的 Prompt KV 作为一条消息，原生写入按 16384 B 的 Layout D 页分别确认，片段与物理字节计数相同，逻辑消息数口径不同。

设备前先在 GPU 申请信用。一次只处理一个专家组，组内保持原行顺序。GPU_to_EXP 打开传输窗口，GateUpDown 节点内按有限窗口完成 D、计算和 E，EXP_to_GPU 在全部行归位后关闭窗口。逻辑边表示整组协议边界。D、E 的每行确认发生在窗口内部。GPU 保留未发送的索引和张量视图。每次运行至多 16 行，结果可见后才归还信用。原内部 deque 只接收已准入的窗口。原生 Die 的等待、运行和完成顺序由 ECG 后端控制，外部状态机在收到记录后按行确认，状态转移没有单独的硬件时钟标定。

单消息采用严格串行背压。压力测试保留 GPU 8 项和通道 4 项的 Adapter 上限，共享端口 free 时间决定排队。EventEngine 使用服务时长，独立核对 start 与 finish。服务时间等于 tCK 乘以建立、完成、同步及所有 burst 的周期总数。到达至接受为准入等待，接受至服务开始为共享资源等待，后者不再进入服务项。GPU 准备、转换及 Layout D 打包不在链路服务中。

一个 Channel 的两个 PC 共用控制器、CA，同 PC 的 Normal/PIM Rank 共用 DQ 和 TSV。栈内基底共享，跨栈由一个假设的 GPU 端口串行。按 769 ps、每两拍 32 B 计，32 个 PC 的单栈理想总和约 665.8 GB/s，标称 1.3 GHz 下约 665.6 GB/s。研究模型的消息能力受目标 PC、共享 GPU、控制开销和服务倍率共同限制。六栈并存不会使单端口上限乘六。端点通信与本地访问以阻塞区间互斥，原生域仍随时间刷新，链路未注入原生 CA 命令流。刷新和端点同拍争用、命令仲裁和 SRAM 实现不能由这组参数证明。

详见 communication_message_schema.json、communication_runtime_tests.json、native_att_messages.csv、native_exp_messages.csv 与 native_six_stack_dispatch.json。未定时阶段只记任务次序、逻辑字节与分片，不生成伪造的到达时间。
