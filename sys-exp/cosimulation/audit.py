from design import *
from collections import Counter
import yaml
def sources():
    version=read('simulator_version_manifest.json')
    assert all(x['commit'] for x in version['components'])
    doc('simulator_environment_audit','本地环境与证据边界',f'''工作根为 {Path.cwd()}。SYS-EXP 是同级独立目录。已复核上一批 SYS-EXP-00/audit-01 的报告和校验清单。版本均为本机快照，用 [版本表](simulator_inventory.csv) 查绝对路径、远端、分支、Tag、工作树及 License，用 [环境清单](simulator_version_manifest.json) 查二进制摘要与 Python 依赖。

{version['environment']['compiler']}，{version['environment']['cmake']}，Python {version['environment']['python'].split()[0]}。离线复用 ext 编译上游 archive，AttAcc 与 LLMSimulator 在独立副本运行已编译程序。原动态库可能按 RPATH 从原只读位置装载，见 logs/ldd.log。LLMSimulator 的历史编译记录与本次运行日志分开保存，未声称重新编译该程序或逐位证明现有二进制的源码对应关系。

另两份 Ramulator2 工作树分别为 3891e06 和 b30320b，均有本地变动。LLMSimulator 内含 b526286 与独立补丁。均不用于联合计时。实验仅需 CPU，未运行真实 GPU 采集。模型和门控来源为 configs/qwen3_30b_a3b.yaml、上一批 router_trace_inventory.csv 及 router_format_check.json。''')
    doc('ramulator2_source_map','上游 b7c7027 源码索引','''以下路径在 AttAcc 子仓库 ramulator2 内通过 git show HEAD:路径读取。实际编译由 original.sh 导出同一提交，确保未带入 AttAcc 工作树变更。

|路径|调用与边界|
|---|---|
|src/main.cpp 与 base/config.h|Factory 建立前端和内存，按时钟比 tick。上游主循环只判前端结束，不能据此推断读已返回|
|src/memory_system/{memory_system.h,impl/generic_DRAM_system.cpp}|send 先映射后送目标 Channel，tick 驱动 DRAM 和各控制器|
|src/base/request.h|地址、类型、source_id、arrive、depart、callback。ReqBuffer 的上限判断使用小于等于，默认 32 时可入 33 项|
|src/addr_mapper/impl/linear_mappers.cpp|ChRaBaRoCo 以传输宽度去低位，再从列向上切片|
|src/dram_controller/impl/generic_dram_controller.cpp|active、priority、读写队列与水位切换。FRFCFS 选择可发请求。读匹配排队写可前递，写不进读回调队列|
|src/dram/impl/DDR4.cpp 与 HBM*.cpp|组织、时序、先决命令、刷新、行状态更新|
|src/dram_controller/impl/plugin/trace_recorder.cpp|可观测指令。独立 driver.cpp 另附 source_id 及实际回调 tick|

控制试验跳过 CPU 前端，由外部驱动 IMemorySystem，读到全部回调。行命中与冲突序列分别观察到 1 ACT 与 8 ACT、7 PRE。原生行分类和精确忙时未导出，保留 N/A。''')
    grid('ramulator2_interface_inventory','entry status semantics evidence','''
Factory::create_memory_system|PASS|创建长期存活的 C++ library 模型|driver.cpp
Python binding|未采用|该提交未验证原生 Python 绑定|CMakeLists.txt
IPC|PASS|S 提交 T 逐 tick 推进 C 观察 R 回调 W 写突发结束|native.py
Trace|支持|LoadStoreTrace 有提前结束风险|src/frontend/impl/memory_trace/loadstore_trace.cpp
IMemorySystem::send|PASS|动态发送并返回 bool|ramulator2_request_trace.jsonl
IMemorySystem::tick|PASS|外部决定提交边沿|driver.cpp
Request::callback|读 PASS|写无原生回调|generic_dram_controller.cpp
IDRAM|PASS|check_ready 与 issue_command|ramulator_bridge/ecg.cpp
IControllerPlugin|PASS|发令时间与解码向量|driver.cpp
资源占用|部分|指令和排队至 CAS 可见，精确 Bank 忙时缺失|ramulator2_smoke_results.csv''')
    doc('ramulator2_hbm_support','HBM 支持与风险','''上游 src/dram/impl 含 HBM、HBM2、HBM3。HBM3.cpp 组织为 Channel、pCH、BG、Bank、Row、Column，未列 Rank。2Gbps 预设含时序待核项，8Gb 预设密度字段实际写为 6 << 10。AllBank 刷新按 rank 取层级，不能直接认定其适配无 rank 的 HBM3。上游八测采用 example_config 已有的 DDR4_8Gb_x8 和 DDR4_2400R，改为两通道单 Rank 和 ChRaBaRoCo。64 B 粒度、行步长 8192 B、Bank 步长 2^29 B、Channel 步长 2^33 B 均只用于 DDR4。

AttAcc 的 attacc_bank.yaml 选 HBM3_8Gb_2R 和 HBM3_5.2Gbps。16 Channel，各有 2 pCH、每 pCH 两 Rank、每 Rank 4 BG × 4 Bank，16384 行和 32 个 32 B 列位置。控制器逐 Channel，AllBankHBM3 逐 pCH 发刷新。nREFI 5070、nRFC 456、nCL 19、nBL 2、nCWL 6。这里没有三种 Die 的物理对应表。''')
    doc('ramulator2_integration_assessment','Ramulator2 接入评估','''上游适合常规请求对照。八个 DDR4 用例均有 submit、accept、命令及回调或写突发末尾，时间单位为各自的 DRAM tick，重试另记。单独的原生回调只覆盖读。对照的 PIM、异构资源与物理写确认仍未验证。选型依据见 [底层对比](dram_backend_comparison.csv)。''')
    doc('attacc_source_map','AttAcc 调用图','''根为 third_party/attacc_simulator。main.py 解析模型与设备，src/config.py 提供设备参数。src/model.py 的 Transformer.build 分别创建 sum 和 gen 阶段并拆分 score、softmax、context。src/system.py 的 System.simulate 汇总分层时间与能耗，_pipeline 与 _ff_parallel 是可选重叠逻辑，复现关闭。src/devices.py 的 GPU 路径估算 tile、算力、流量与带宽，PIM 路径按 X2G 字节和接口带宽估算通信。

src/ramulator_wrapper.py 的 output 查缓存，未命中由 run_ramulator 生成 Trace 和 YAML 并调用独立进程。ramulator2/src 内的 PIM_DRAM_system.cpp、hbm3_pim_controller.cpp、pim_scheduler.cpp、HBM3-PIM.cpp 分别负责分发、队列、选择和设备时序。''')
    doc('attacc_execution_flow','原始系统的计时语义','''score 入口请求整个 Attention 粒度的 PIM 计时，其他 MATMUL 分支可返回零。包装器读取 memory_system_cycles 和命令统计，按 0.769 ns 转换并缓存。外层包含分析式 GPU 和通信与独立 DRAM 子任务，属于 OFFLINE_TRACE_INTEGRATION。没有向自研 PU 逐字回送 ready 的接口。

A04 与 A05 的 1 头 128 长度 Trace 有 153 行，包括 80 条屏障。PIM scheduler 会移除队首屏障并限制后续重排，发令记录不能与输入屏障数等同。A06 在临时副本移除结果缓存后执行，实际内部记录 L=129、每 HBM 3 头、229 周期，与 A05 的 273 周期来自不同请求。''')
    diff=[r.split()[2].split('/stock/')[-1] for r in (D/'orig/ramulator.patch').read_text().splitlines() if r.startswith('diff -ruN ')]
    assert len(diff)==32
    doc('attacc_ramulator_diff','同源逐文件差异','''以 b7c70275f04126c647edb989270cc429776955d1 的 git archive 对照当前 ramulator2/src，diff -ruN 覆盖 tracked 修改和工作树新增文件。32 条差异见 [完整补丁](orig/ramulator.patch)。范围为 src，配置和二进制另有摘要。主循环追加 is_pending 排空。新增 PIMLoadStoreTrace、请求类型 4–13、PIMDRAM、HBM3-PIM 映射与设备、刷新和调度。常规与 PIM 共享通道控制器、命令选择与设备时序。控制器每 tick 有第二条兼容命令的尝试，不能按插件调用次数累加时钟。

Bank、BG 和 buffer 示例分别有生成器及配置。MACAB、MACSB、MACPB 控制粒度与 ACT、PRE、nCCD 等约束来自 AttAcc 命令表。没有本研究的 VTB、Extended-M6、E3、ECG 或精确 MAC lane 回调。不得把预置 MAC 命令时延再加到自研 PU。

'''+'\n'.join('- '+s for s in diff))
    issued=Counter(line.split(',')[1].strip() for f in (D/'orig/attacc_bank').glob('cmd.log.*') for line in f.read_text().splitlines())
    commands='MACAB MACSB MACPB WRGB MVSB MVGB SFM SETM SETH BARRIER ACTAB ACTSB ACTPB PRESB PREPB'.split()
    names='MAC_AB MAC_SB MAC_PB WR_GB MV_SB MV_GB SFM SET_MODEL SET_HEAD BARRIER'.split()
    table('attacc_pim_command_inventory.csv',[dict(command=c,request='PIM_'+names[i] if i<10 else 'prerequisite',request_id=i+4 if i<10 else '',issued_A05=issued[c],
          role=role,source='src/dram/impl/HBM3-PIM.cpp:63-138 + orig/attacc_bank',scope='AttAcc only, no PU completion') for i,(c,role) in enumerate(zip(commands,
          'all-bank same-bank per-bank GEMV_write softmax_move GEMV_move softmax set_model set_head ordering ACT_all ACT_same ACT_per PRE_same PRE_per'.split(),strict=True))])
    log=(D/'logs/bank.log').read_text()
    assert 'memory_system_cycles: 273' in log and len((D/'orig/attacc_bank.trace').read_text().splitlines())==153 and issued['MACAB']==32
    sys=rows('orig/output.csv')[0]
    assert sys['model']=='GPT-175B' and rows('orig/ramulator.out')[0]['cycle']=='229'
    grid('attacc_baseline_reproduction','id model batch input output type command result status evidence',f'''
A04|1 head d128|N/A|128|N/A|bank|python ramulator2/trace_gen/gen_trace_attacc_bank.py --dhead 128 --nhead 1 --seqlen 128 --dbyte 2 --output ramulator2/trace_gen/attacc_bank.trace|153 lines|PASS|orig/attacc_bank.trace
A05|1 head d128|N/A|128|N/A|bank|./ramulator2 -f attacc_bank.yaml|273 cycles, MACAB 32 SFM 1 WRGB 8 MVSB 24 MVGB 8|PASS|logs/bank.log
A06|GPT-175B|1|128|2|bank|python main.py --system dgx-attacc --gpu A100a --ngpu 8 --model GPT-175B --lin 128 --lout 2 --batch 1 --pim bank|gen {sys['g_time (ms)']} ms, 8 A100a, W16A16|PASS|orig/output.csv''')
    doc('attacc_integration_assessment','AttAcc 的复用范围','''选择修改版的 HBM3-PIM 设备、地址映射、原生 RD 回调、刷新及 IDRAM 就绪接口。原 PIM 命令只供基线和语义参考。完整 AttAcc 系统的缓存与退出边界不适合连续状态。必须补充本地返回命令或等价数据口、写确认、统一控制器与物理线路后才能验证真实内部路径。''')
def llm():
    doc('llmsimulator_source_map','LLMSimulator 路径','''根为 third_party/LLMSimulator。config.yaml 配置设备和运行批次。src/model/{model_config.h,llm.cpp} 构造形状和模型，src/module/{decoder,layer,expert,route,communication}.cpp 组织层、路由和通信。src/scheduler/{scheduler,sequence}.cpp 管理请求与专家计数。src/hardware/cluster.cpp 驱动迭代，src/hardware/executor.cpp 按处理器枚举装配函数表，src/hardware/*_impl.cpp 返回耗时。src/dram/dram_interface.cpp 连接独立补丁版存储后端。

本次用原配置和原 build/run。stdout 的 Total 来自 scheduler->total_time，单位 ns。timeboard 的 LLM 行是单次模块树。第一次运行输出目录不存在，保存了 stdout，随后在临时副本建立 data 再跑，原 CSV 有四行数据，不能补写为五行。见 logs/llm.log、logs/llm_csv.log 和 orig/data。''')
    grid('llmsimulator_model_support','feature status evidence scope','''
模型配置|有|src/model/model_config.h|DeepSeekV3、Llama 等预设
Transformer|有|module/decoder.cpp|模块图
MHA|结构支持|model_config.h glam|未单测
GQA|结构支持|hardware/attention_gen_impl.cpp|KV 头比，未单测 Qwen
MQA|待验证|attention_gen_impl.cpp|单 KV 头还需检查并行分片
MLA|有|module/layer.cpp|默认示例，排除目标验证
MoE|有|module/expert.cpp|原生模块
Routed Expert|有|module/route.cpp|聚合专家形状
Shared Expert|有|expert.cpp:88,199|按配置实例化
Top-K|有|route.cpp:152|数量约束
Dispatch|部分|module/communication.cpp|按 token 计数估算
Prefill|结构支持|scheduler.cpp, attention_sum_impl.cpp|本次未测
Decode|PASS|logs/llm.log|默认合成模式
KV Cache|有|attention_gen_impl.cpp|形状和复用
Batch|有|scheduler.cpp|running_queue
Tensor Parallel|有|module/parallel.cpp|设备分组
Expert Parallel|有|communication.cpp|跨设备 scatter/gather
GPU|分析式|hardware/hardware_config.h|无目标标定
容量|有|hardware/cluster.cpp|ACT Weight Cache
通信|分析式|communication.cpp|互连与固定成本
Qwen3 MoE|BLOCKED|configs/qwen3_30b_a3b.yaml 对比 model_config.h|目标 GQA 与路由、QK Norm、加权合并未全验证''')
    grid('llmsimulator_operator_inventory','operator model includes_memory source limitation','''
QKV|线性层理论算力及流量|是|module/layer.cpp + hardware/linear_impl.cpp|目标头形状未校验
O Projection|线性层|是|linear_impl.cpp|无标定
GPU Attention|分阶段计算和 KV 流量|是|attention_gen_impl.cpp + attention_sum_impl.cpp|分支不同
Expert GEMM/GEMV|按专家 token 形状线性层|是|expert.cpp + linear_impl.cpp|不能再计冷权重
Router|gate_fn 线性投影与 GateUpdate|投影含|expert.cpp:142-152|无实测 TopK
RMSNorm|LayerNorm 代理|是|module/layernorm.cpp|目标 RMS 语义待验
Weighted Combine|聚合与传输|部分|module/communication.cpp|未证分权重逐 token
LM Head|形状构建|未证|module/lm_head.cpp|示例 0 us
Sampling|未定位完整计时|未知|模型末端与 scheduler|BLOCKED''')
    doc('llmsimulator_gpu_model_audit','GPU 算子计时','''hardware/linear_impl.cpp:25–62 采用 2mkn 次运算和 (mk+kn+mn)×元素字节的流量，用峰值算力与内存带宽估计，取 compute 与 memory 较大值。use_ramulator 分支改走存储请求，默认 off。attention_sum_impl 与 attention_gen_impl 在分阶段路径估算计算、缓存与读写。硬件预设来自 hardware_config.h，不是目标 GPU 的实测查表。通信按节点内外数据量、带宽、固定开销和并行关系估算。

LayerNorm 有 max 计时，LM Head 的 forward 只构建输出形状，原日志末尾为 0 us。不得把零当作测得的真实延迟。未发现该示例使用目标内核 profiling、完整 launch 与同步校准。将来只能在独占模式下使用算子含访存总时长，或拿到分离计算及流量后替换内存路径并重建重叠。''')
    doc('llmsimulator_router_interface','路由兼容性','''scheduler.cpp:139–177 提供等分、均匀随机及离散偏斜选择，initExpertList:511 起读 Sum/Gen 和双专家字段，存在缺文件回退。route.cpp 的 GateUpdate 聚合专家 token 数，未验证接收 Qwen3 Top‑8 权重或实际派发。在正式模式必须拒绝静默回退。

本次 validate.router 读取已存 kv_b16_c4k/router.jsonl，校验摘要、token_id、step、layer、8 个不同的 expert_ids、归一化 expert_weights 和计数，6144 行共 49152 次门控选择。需要显式 request 与 token 对应、阶段、共享专家、顺序和派发确认。此处仅是独立格式验证，未接入 LLMSimulator 原生调度，也未以 Decode 替代 Prefill。''')
    doc('llmsimulator_backend_extension','外部设备接入','''Executor::init 通过处理器枚举填充线性、激活、Attention 等函数表。可扩展枚举与表并在 attention.cpp 和 expert.cpp 截取任务，但需要把同步返回的 ExecStatus 改成等待外部完成的 continuation。需保留设备时钟、缓存与队列，并使冷专家从原 GPU 时间中退出。当前 device_time、TimeBoard 与自有 DRAM 接口没有可直接复用的 SYS-EXP 完成协议。''')
    doc('llmsimulator_integration_assessment','复用决策','''保留其模块图、算子规模、内存流量和通信拆分作为参考，原生程序作为默认示例基线。缺少目标模型逐算子验证和外部状态共享，因此本阶段不使用它驱动全局时钟，也不把默认示例的测算作为 GPU 标定。''')
    log=(D/'logs/llm_csv.log').read_text()
    total=re.search('Total: ([0-9.]+)\n',log).group(1)
    assert '[Decode Mode]' in log and len(rows(next((D/'orig/data').glob('*.csv'))))==4
    table('llmsimulator_baseline_results.csv',[dict(model='deepseekV3',hardware='8 B100',batch_max=32,input_length=1024,output_length=10,iterations=5,
        csv_rows=4,mode='synthesis decode, use_ramulator off',status='PASS',command='./run ../config.yaml',scheduler_total_ns=total,source='logs/llm_csv.log + orig/config.yaml',timing='analytic')])
if __name__=='__main__':sources();llm()
