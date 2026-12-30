# CUDA 单机采集入口

使用可用目标卡对应的 CUDA 版 PyTorch，优先复现 A800-SXM4-80GB 历史软件栈。空闲卡上先运行一个点，再按阶段运行。每个输出目录必须是新目录。使用 --match 仅执行选中的点，其他点保持阻塞。以下命令在批次根目录执行，测量文件写入独立目录。

~~~bash
python gpu_benchmark_scripts/benchmark.py /tmp/gpu-check --cuda --match '^G0000 '
python gpu_benchmark_scripts/benchmark.py /tmp/gpu-table --cuda
python gpu_adapter.py /tmp/gpu-table /tmp/gpu-reviewed --reviewed
~~~

最后一条命令仅在人工核对设备独占、频率、内核名、精度、数值、原始分布和环境记录之后执行。不得混用不同设备或实现。若检测到干扰、OOM、无法读取内核或不同 SDPA 后端，需要隔离对应记录再测。默认不加 --cuda 只做形状、CPU 和环境检查。复现本轮无卡证据使用批次 reproduce.sh。不可用设备上不得以 CPU 结果替代 CUDA Event。

每点 20 次预热、100 次 CUDA Event 采样，记录同步前主机调用及等到结束事件的墙钟。固定输入，压力模式在区间外写 128 MiB，不能保证所有缓存失效。独立 profiler 调用保留 CUDA 内核名。SyncProbe 只看主机，LaunchProbe 为单元素加法代理。DeviceCopy 仅单卡显存。显存峰值按点扣除基线，保留 allocator reserved 总量。按点测得的增量不能直接相加。真实库临时区和完整生存期另需同一次运行采集。

专家单点按实际行数查询。UnevenExperts 使用不等行数依次调用，未启用专有 grouped GEMM。FullLogits 为附加诊断，有显存不足风险。expert 行中的 batch_size 与 sequence_length 为 0 表示独立于批次。Decode 的 sequence_length=1 表示当前投影长度，15 步复用形状，KV 历史由 ATT 负责。每个测点的输入输出形状在 tensor_shapes 中，id、索引和 TopK 序号使用 int64，路由概率与 Combine 累加为 FP32。

