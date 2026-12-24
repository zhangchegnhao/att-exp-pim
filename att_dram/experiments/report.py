from statistics import mean

import numpy as np

from .figures import LABELS, avg, passed, select


def maximum(rows, key='max_abs'):
    return max(float(r[key]) for r in rows)


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def values(rows, key):
    return ' / '.join(map(str, sorted({int(r[key]) for r in rows})))


def report(root, data, spec, env, audit, units, ready):
    c, t, v = (spec[k] for k in ('hardware', 'tolerances', 'validation'))
    rows = data['functional_validation']
    main = [r for r in rows if r['suite'] != 'rounding']
    base = select(main, suite='baseline')
    f32, f16 = (select(main, weight=w) for w in ('fp32', 'fp16'))
    h = data['hierarchical_reduction']
    smu = data['smu_validation']
    dyn = data['dynamic_kv_validation']
    paired, alt = select(base, weight='fp16'), select(rows, suite='rounding')
    status = '通过，可进入 ATT-EXP-01 的实验准备工作' if ready else '未通过，需先定位失败项'
    lines = []
    add = lines.append
    add(f"""# ATT-EXP-00 · Att-DRAM 功能验证

**结论　{status}。** 本批次共 {len(rows)} 个完整 Decode 用例，逐元素对照 FP64 与 FP32。动态追加另测 {len(dyn)} 个前缀。未启动性能实验，所有硬件参数仍为候选值。

## 1. 实验目标

验证三种 Head 共享方式、非对称 KV 布局和三种 PU 在同一条 QK → BG Softmax → PV → Bank SMU → BG 树 → PCH SRNU 路径上的数值一致性，量化权重舍入和归约顺序的误差。

## 2. 候选架构配置

|项目|本批次默认值|
|---|---|
|Query / KV Heads|{c['heads']} / {values(base,'kv_heads')}|
|Head 维度、Block、Tile|{c['dim']}、{c['block']}、{c['tile']}|
|MAC Lane、KV 字|{c['lanes']}、{16*c['lanes']} bit|
|Spatial 分段、最大活动 Head|{' / '.join(f'{w}×{g}' for w,g in c['spatial_modes'])}、{c['max_active']}|
|Bank/BG、BG/PCH|{c['banks']}、{c['bgs']}，逻辑映射|
|SMU / SRNU FMA Lane|{c['smu_lanes']} / {c['srnu_lanes']}|
|数值格式|输入 FP16，积累、Score、状态 FP32，权重 FP16 或 FP32|

## 3. 实验环境

{env['platform']}，Python {env['python']}，PyTorch {env['torch']}，NumPy {env['numpy']}，Matplotlib {env['matplotlib']}，PyYAML {env['yaml']}。CPU 单线程，关闭梯度，随机种子为 {v['seeds']}。各随机子用例的实际种子见 functional_validation.csv。运行命令和各文件 SHA-256 见 [manifest](manifest.json)。

## 4. 实现与检查点

- K 以 Token 为行。V 物理轴为 Tile、Feature、Tile 内 Token。未满 Tile 单独暂存，读取时旁路，整 Tile 后写回。填充位置不发出有效 MAC，也不进入最大值和指数和。
- MHA/GQA 按 KV Head 分配 ACG，超过每 PCH 的 BG 数时延伸至下一逻辑 PCH。ACG 内按 Block 轮转 Bank。MQA 先轮转 ACG，再轮转 Bank，每块仅存一份。
- Fixed 每次处理一个 Head。Temporal 逐字锁存并依次更新多个 Head。Spatial 对子字广播和分段求和，尾批补空槽，输出仅保留活动 Head。QK、PV 走同一套 Lane 树。
- BG Softmax 只给出块最大值、指数和与权重。Bank 首块直通，后续按最大值对齐。BG 相邻 Bank 两两配对，奇数项直通，复用 SMU。SRNU 归并同 Head 的 BG 状态。跨 PCH 时继续传递未归一化三元组，全部合并后只除一次。

## 5. Golden Reference 与判据

每个输入先量化一次到 FP16。独立参考路径把连续的 Hq/Hkv 个 Query 组成一组，在 FP64 和 FP32 分别执行矩阵乘、缩放、掩码 Softmax 和加权求和。全 Mask 或无 Token 输出零。空状态只允许最大值为 −∞，合并时先屏蔽空操作数，避免 −∞ 相减。

每个元素必须对两级参考分别满足 |输出−参考| ≤ atol + rtol × |参考|，非有限输出直接失败。FP32 使用任务给定候选值 atol={t['fp32']['atol']:g}、rtol={t['fp32']['rtol']:g}。FP16 的 atol={t['fp16']['atol']:g}、rtol={t['fp16']['rtol']:g}，以 1 附近约 9.77×10⁻⁴ 的一个 FP16 间距为量级，为近零抵消保留绝对项。阈值用于本输入尺度的回归筛查，不构成最坏情况误差界。

逐 Head 的相对 L2 在参考范数为零时记录绝对 L2，同时标记 zero_reference。两个零向量的余弦记 1，仅一方为零时记 0。

## 6. 实际测试矩阵

|维度|已执行值|
|---|---|""")
    for key in ('heads','kv_heads','ratio','dim','length','block','tile','banks','batch','segments'):
        add(f"|{key}|{values(rows,key)}|")
    add(f"""
基础矩阵对相同输入运行 {len(base)} 个 Attention、PU 模式与权重组合。额外 {len(alt)} 组只改变 FP16 的分母规则。边界长度按固定 MQA 几何单独扫描。每个主种子执行指定分布和 {v['random_per_seed']} 组随机几何，每组比较两种权重。分布为 {', '.join(sorted({r['distribution'] for r in rows}))}。额外的 {v['tail_heads']} 个 Query 共享 {v['tail_kv']} 个 KV，用于触发尾批。采用分层抽样，未穷举笛卡尔积。

## 7. 实测结果

[单元与集成测试](unittest.txt) 共 {units['run']} 项，失败 {units['failed']} 项。下表各行独立计数，逐 Head 行包含两个参考版本，归约行包含同一输入的多条路径。

|原始表|通过 / 总数|通过率|
|---|---:|---:|""")
    for name, label in LABELS.items():
        a = data[name]
        add(f"|[{label}]({name}.csv)|{passed(a)} / {len(a)}|{passed(a)/len(a):.2%}|")
    add("""
下表按主矩阵逐用例汇总，与 FP64 比较。均值为等权用例均值，P95 为用例最大绝对误差的第 95 百分位。单独的舍入对照不进入此表。

|权重|用例|最大绝对误差|P95|平均 MAE|平均 RMSE|最大相对 L2|最低余弦|NaN / Inf|
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for group in (f32, f16):
        p95 = np.percentile([float(r['max_abs']) for r in group], 95)
        add(f"|{group[0]['weight'].upper()}|{len(group)}|{maximum(group):.4e}|{p95:.4e}|"
            f"{avg(group,'mean_abs'):.4e}|{avg(group):.4e}|{maximum(group,'relative_l2'):.4e}|"
            f"{min(float(r['cosine']) for r in group):.10f}|{total(group,'nan_count')} / {total(group,'inf_count')}|")
    add(f"""
共对 {total(rows,'elements'):,} 个输出标量分别做两级比较。相对 FP32 Reference 的最大绝对误差为 FP32 权重 {maximum(f32,'fp32_max_abs'):.4e}、FP16 权重 {maximum(f16,'fp32_max_abs'):.4e}。两级参考间最大差值为 {maximum(rows,'reference_gap'):.4e}。

## 8. 图表分析

![Fig. 1 不同 Attention 的误差](figures/fig1_attention.png)

Fig. 1 固定基础形状，按 Attention 汇总各 PU 模式。""")
    for att in ('MHA','GQA','MQA'):
        a = select(base, attention=att)
        if a:
            add(f"- {att} 的 FP32 / FP16 平均 RMSE 为 {avg(select(a,weight='fp32')):.3e} / {avg(select(a,weight='fp16')):.3e}。")
    add("""
![Fig. 2 不同 PU 的误差](figures/fig2_pu.png)

Fig. 2 的 Spatial 包含三种分段宽度。作为数据流核对，下面列出同一个 GQA 基础用例的计数。有效字节只计有效 FP16 元素。每个 K 行或 V Tile 的每个 Feature 各自按字对齐，部分有效字计一次读取，整字无效时跳过。

|PU|分段数|逻辑 MAC|有效 KV 字节|KV 字读取|
|---|---:|---:|---:|---:|""")
    for r in select(data['pu_operation_count'], suite='baseline', attention='GQA', weight='fp32'):
        add(f"|{r['pu']}|{r['segments']}|{r['macs']}|{r['kv_bytes']}|{r['kv_words']}|")
    add("""
读字计数随同一 KV 组所需的 Head 批数变化，逻辑 MAC 覆盖相同的有效 Token。计数未建模 DRAM 事务、时延或加速比。

![Fig. 3 序列长度](figures/fig3_length.png)

Fig. 3 各长度保留配对输入。长度 1 时权重和分母均为 1，输出精确回传 V。不同长度使用不同随机样本，不能据此推断误差随长度单调变化。""")
    for w in ('fp32','fp16'):
        group = select(main, suite='length', weight=w)
        worst = max(group, key=lambda r:float(r['rmse']))
        longest = max(group, key=lambda r:int(r['length']))
        add(f"- {w.upper()} 的峰值 RMSE 为 {float(worst['rmse']):.3e}（L={worst['length']}），"
            f"L={longest['length']} 时为 {float(longest['rmse']):.3e}。")
    add(f"""
![Fig. 4 权重精度](figures/fig4_weight.png)

Fig. 4 默认将指数先舍入为 FP16，PV 与分母都使用同一份权重，分母用 FP32 求和。配对基线中，FP32 平均 RMSE 为 {avg(select(base,weight='fp32')):.4e}，FP16 同舍入为 {avg(paired):.4e}。若仅 PV 舍入，分母保留 FP32 指数，平均 RMSE 为 {avg(alt):.4e}，相对同舍入变化 {(avg(alt)/avg(paired)-1):+.2%}。这项对照只适用于当前样本。

![Fig. 5 归约顺序](figures/fig5_merge.png)

Fig. 5 使用相同的可追踪用例。Bank 和 BG 截点将剩余状态顺序合并后才归一化。普通公式与单 γ 公式在实数下等价，因为较大最大值对应的指数系数为 1。独立 SMU 测试中两式输出最大差为 {maximum(smu,'merge_delta'):.4e}。全链路普通公式对默认路径最大差为 {maximum(select(h,order='ordinary'),'delta_to_pch'):.4e}，逆序对默认路径最大差为 {maximum(select(h,order='reverse'),'delta_to_pch'):.4e}。FP32 运算顺序和乘加舍入可能改变末位。

![Fig. 6 通过率](figures/fig6_pass.png)

Fig. 6 中布局共发现 {sum(total(data['kv_layout_validation'],k) for k in ('k_errors','v_errors','mask_errors','valid_padding'))} 个元素或掩码错误。追加前缀为 {values(dyn,'length')}，其中 {sum(int(r['pending'])>0 for r in dyn)} 次包含尚未刷回的 Tile，追加测试最大绝对误差为 {maximum(dyn):.4e}。

## 9. 数值误差来源

Lane 树与跨字累加改变点积结合顺序，指数舍入改变局部权重，分层合并引入重缩放和再次求和。输入量化由两条路径共享。极端试验将 Q、K 分别放大 {v['scales']['extreme']} 倍，测试指数下溢和近似单点选择。近零阈值取 |参考| ≤ {t['near_zero']:g}，单独报告绝对误差。""")
    for group in (f32, f16):
        extreme = select(group, distribution='extreme')
        worst = max(group, key=lambda r:float(r['max_abs']))
        add(f"- {group[0]['weight'].upper()} 有 {total(group,'near_count'):,} 个近零元素，最大绝对误差 {maximum(group,'near_max_abs'):.3e}。"
            f"极端组平均 RMSE {avg(extreme):.3e}，最大绝对误差 {maximum(extreme):.3e}。"
            f"主矩阵最差用例为 #{worst['case']}（{worst['distribution']}，{worst['attention']}，{worst['pu']}）。")
    failures = [(name, r) for name, table in data.items() for r in table if r['passed'] != 'True']
    add(f"""
## 10. 失败案例与修复记录

本批次 CSV 检查失败 {len(failures)} 行。""")
    for name, row in failures[:10]:
        add(f"- {name}，用例 {row.get('case',row.get('scenario','append'))}，最大误差 {row.get('max_abs','见原始表')}。")
    if ready:
        add("定向测试与本批次未发现需修改模型的失败案例。未调宽阈值，未剔除失败数据。")
    add(f"""
冻结区前后覆盖 {audit['files']:,} 个普通文件，其中原 results 下 {audit['results']:,} 个。变更 {len(audit['changed'])} 个，范围不含 .git、.venv 和新增的 att_dram。详见 [核验记录](frozen_audit.json)。

## 11. 当前限制

仅验证 CPU 上的单 Query Token Decode，使用有限 FP16 输入、Batch 共享长度和每个样本的 Token Mask。不覆盖 MLA、训练、Prefill 或整模型。Bank 和 BG 为逻辑归属，独立工作项向量化执行。指数函数、求和和乘加使用 PyTorch，未模拟定点近似、精确硬件舍入、真实调度、冲突、物理地址位或 HBM3 拓扑。主矩阵只对选定形状和种子提供证据。

## 12. ATT-EXP-01 准备情况

{status}。后续可用固定输入、逐 Head Golden、块地址和计数作为微架构回归基准。周期、带宽、面积、功耗和整机指标均未测量。参数未冻结。
""")
    (root / 'ATT-EXP-00_report.md').write_text('\n'.join(lines))
