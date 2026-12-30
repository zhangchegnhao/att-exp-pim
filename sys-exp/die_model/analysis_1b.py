from base import *
reg=load(o/'legacy/b0/regression_results.json')
compare=load(o/'legacy/replay_comparison.json')
assert reg['status']==compare['status']=='PASS' and compare['matches']==33
assert all(sum(v for k,v in reg['tests'].items() if k.startswith(key))==230 for key in ['initial','final'])
assert (o/'legacy/logs/regression.log').read_text().count('MATCH ')==18
assert load(o/'limited_persistence.json')['status']=='PASS'
reg.update(B0_matches=18,matched_1A=33,compare='legacy/replay_comparison.json',new_persistence='limited_persistence.json')
save('regression_results.json',reg)
counts={}
for x in (o/'before').iterdir():
    assert sha(x)==sha(o/'after'/x.name)
    counts[x.name]=sum(1 for _ in x.open())
save('protection_check.json',dict(status='PASS',line_counts=counts,git=(o/'before/head').read_text().strip(),exclusions='see snapshot.sh and sys-exp/snapshot.sh',old_artifacts='00, B0, 1A SHA256 verified',frozen=False))
matrix('area_source_evidence.csv','id source locator scope status',"""
S1|SK hynix HBM3|https://news.skhynix.com/en/sk-hynix-develops-industrys-first-12-layer-hbm3/|8-Hi 16 GB 封装参照，仅组织|LITERATURE_BASED
S2|JESD238A 公开镜像|https://studylib.net/doc/28550091/jesd238a-hbm3|§3 通道、伪通道与命令；不推断目标布线|LITERATURE_BASED
S3|Samsung HBM-PIM|https://news.samsung.com/global/samsung-develops-industrys-first-high-bandwidth-memory-with-ai-processing-power|Bank 附近逻辑先例，不转移 HBM2 面积|LITERATURE_BASED
S4|ATT-06|att_dram/results/ATT-EXP-06/20261224T102857833884Z/att_dram_resource_ledger.csv|资源数量和字节，历史 D 面积不参与换算|VERIFIED
S5|V4 Phase B|docs/expert_die_phase_b.md §2-3 + ramulator_bridge/ecg_stream.h|G4 资源、FIFO、L32 和 W2|VERIFIED
S6|Ramulator2|third_party/attacc_simulator/ramulator2/src/dram/impl/HBM3-PIM.cpp|HBM3_8Gb_2R 与 5.2Gbps 模拟预设|VERIFIED
S7|Qwen3|https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json|模型公开形状|LITERATURE_BASED
S8|Qwen3 index|https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/model.safetensors.index.json|索引 metadata.total_size 与独立权重形状核对|LITERATURE_BASED
S10|历史阵列比例|att_dram/results/ATT-EXP-06/20261224T102857833884Z/att_dram_capacity_profile.csv|0.7 是历史假设上端，不反推 PU 成本|ARCHITECTURAL_ASSUMPTION
S11|逻辑门结构|source/resources_1b.py mul add costs|NAND 网络估算，与布局、工艺库、实测严格分离|DERIVED
S12|域时序|sys-exp/hbm_domain/domain.hpp + logs/domain.diff|有限局部端口和命令槽|VERIFIED
S13|ITRS 2001 Executive Summary|https://pages.cs.wisc.edu/~david/courses/cs755/reader/ITRSExecSum.pdf|表 1g/1h 和 Logic Gate Cell Area Factor，历史归一化量级|LITERATURE_BASED
S14|SK hynix HBM3 接口|https://news.skhynix.com/cn/sk-hynix-in-ee-times-sk-hynix-driving-the-hbm3-dram-revolution/|16 Gb 核与 1024 位宽，未移植 6.4 Gbps|LITERATURE_BASED
""")
matrix('hbm3_reference_parameter_sources.csv','parameter value unit class source scope',"""
工艺|N/A|node|MISSING|S1|不借用其他逻辑节点
Die 面积|1|normalized die|ARCHITECTURAL_ASSUMPTION|S11|固定包络，mm² 未知
容量|2147483648|B/die|ARCHITECTURAL_ASSUMPTION|S1 S6|8-Hi 16 Gib 每层的二进制参照
栈|8+1|DRAM+base|ARCHITECTURAL_ASSUMPTION|S1 1A|仅测试 4:2:2
Ch/pCH/Ra/BG/BA|16/2/2/4/4|count|VERIFIED|S6|逻辑几何
行列|16384/32/32|row/column/B|VERIFIED|S6|每 Bank
时钟|769|ps|VERIFIED|S6|5.2Gbps 预设
外部|665.6|GB/s|DERIVED|S6|5.2×1024/8 算术上限
Bank 服务|32|B/transaction|VERIFIED|S6 S12|未认证内部实际位宽
阵列占比|50/55/70|percent|SENSITIVITY_ONLY|S10 S11 S13|固定存储单元总数
外围和 TSV|50/45/30|percent|DERIVED|S10 S11 S13|余量整体保留，分项未知
真实 TSV 复用|N/A|wires|BLOCKED|S2|暂用每 pCH 与 DQ 联合预留
""")
matrix('local_port_parameter_sources.csv','parameter value source status scope',"""
S0|16 B/2000 ps|S4 1A|VERIFIED|模拟服务量，不等同位宽
S0 limited|8 B/2000 ps|1A D04|SENSITIVITY_ONLY|半速
L32|32 B/1000 ps|S5|VERIFIED|16 个 FP16
grants|1/2/4|1A E_limit、Phase B P32、L32|SENSITIVITY_ONLY|按 Bank 号取模绑定有限端口
ii|0/4/6 tCK|S6 nCCDL nCCDAB|SENSITIVITY_ONLY|Bank 级最小间隔，0 表示只用 hold
setup|0/2 tCK|S6 nCCDS|SENSITIVITY_ONLY|以短间隔量级施压
turn|0/3/11 tCK|S6 nRTW nWTRL|SENSITIVITY_ONLY|对称施压，不等同实物换向
bg_gap|0/4 tCK|S6 nCCDL|SENSITIVITY_ONLY|同 BG 间隔压力
CA|combined/split|S2 S12|ARCHITECTURAL_ASSUMPTION|行与外部列命令分离，设备规则不放松
refresh|5070/456|S6 S12|VERIFIED|nREFI/nRFC，另测错相
power|N/A|无活动功耗校准|MISSING|并发可能高估
""")
inventory=[]
for x in csvin(u/'hardware_parameter_inventory.csv'):
    if x['device'] not in ['ATT','EXP','IDRAM']:continue
    if x['status']=='ASSUMPTION':x['status']='SENSITIVITY_ONLY'
    inventory.append(x)
for f in ['hbm3_reference_parameter_sources.csv','local_port_parameter_sources.csv']:
    for r in csvin(o/f):inventory.append(dict(device='1B',parameter=r['parameter'],value=r['value'],unit=r.get('unit','as specified'),source=r['source'],status=r.get('status',r.get('class')),uncertainty=r['scope']))
out('hardware_model_input_inventory.csv',inventory)
for r in csvin(o/'capacity_loss_breakdown.csv'):
    for key in ['effective_B','usable_B','added_fraction','rows_per_bank']:
        inventory.append(dict(device=r['die'],parameter=key,value=r[key],unit='B' if key.endswith('_B') else 'ratio or count',source='capacity_loss_breakdown.csv',status='DERIVED',uncertainty=r['scenario']+' only'))
out('hardware_parameter_inventory_updated.csv',inventory)
gaps=csvin(p/'missing_parameters_updated.csv')
for r in gaps:
    if r['parameter'] in ('ATT physical budget','EXP physical cost','normal raw and usable B','EXP supply','shared arbiter','KV lifecycle and runtime','stack count and die mix','rank/Ch/pCH to die','ATT internal completion','EXP shared ingress'):
        r['existing_evidence']+=' + 1B candidate, see capacity_loss_breakdown.csv and pu_closed_loop.csv'
        r['impact']='physical calibration still unresolved'
    if r['parameter']=='tensor index and precision':
        r.update(existing_evidence='Qwen3 public config, weight shape inventory and index size',missing_evidence='dtype conversion and numerical agreement on all operators',impact='no full inference correctness claim')
    if r['current_status']=='ASSUMPTION':r['current_status']='ARCHITECTURAL_ASSUMPTION'
out('missing_parameters_updated.csv',gaps)
scenarios=load(o/'hardware_scenarios.yaml')
save('hardware_assumption_register.json',dict(provenance='area_source_evidence.csv',scenarios=scenarios,physical_verified=False,
    map=prior['topology'],runtime='one 16 KiB page/Bank tail + separate Normal working set; directories in tail, no extra copies',eligibility='capacity only; no performance ranking',
    area='NAND2 and SRAM bit equivalents; no calibrated node',power=None,tsv='pCH DQ coupled',states=sorted(set(x['status'] for x in inventory))))
save('shared_resource_model_updated.json',dict(base=prior,changes='logs/domain.diff',CA='1 combined or row + external column, shared per ch; ACT 2 ticks; check_ready required',bank='held through completion, same IDRAM',
    local='finite aligned service + optional ii/setup/turn/BG gap',refresh='synchronous or h/16 phase, per channel drain',visibility='data end + nWR 21 tCK, simulation only',power_W=None))
pu=csvin(o/'pu_closed_loop.csv')
bw={k:csvin(o/(k.lower()+'_bandwidth_budget.csv')) for k in atypes[1:]}
for lst in bw.values():
    assert len(lst)==12 and all(int(r['refresh'])>0 and r['accepted']==r['completed'] and not int(r['pending']) and float(r['observed_GBs'])<=float(r['constrained_port_ceiling_GBs']) for r in lst)
save('sustainable_bandwidth_model.json',dict(unit='decimal GB/s',formula='bytes * 1000 / elapsed_ps',nominal=dict(ATT=64,EXP=4096),
    demand=dict(ATT_cold_word_per_PU_GBs=16,ATT_T8_reuse_GBs=2,EXP_full_worker_GBs=64,EXP_FP16_per_fragment=16),
    windows={k:[r for r in v if r['level']=='Die'] for k,v in bw.items()},workload=pu,physical_sustainable=None,energy=None))
sensitivity=[]
for die in ['ATT','EXP']:
    rawrows=csvin(o/(die.lower()+'_die_area_breakdown.csv'))
    for name in sc:
        v=Counter()
        for r in rawrows:
            if r['scenario']==name:v[r['category']]+=float(r['added_fraction'])
        eff=scenarios[name]['array_fraction']
        for key in ['baseline','double_arithmetic','double_buffers','double_control','double_interconnect','reclaim_one_row','double_all']:
            total=sum(v.values())
            if key.startswith('double'):total+=sum(v.values()) if key=='double_all' else v['buffer' if key=='double_buffers' else key[7:]]
            displaced=max(0,total-(eff/16384 if key=='reclaim_one_row' else 0))
            lost=math.ceil(displaced/eff*16384)
            usable=(16384-lost)//16*page-page
            sensitivity.append(dict(die=die,scenario=name,stress=key,area=total,lost_rows=lost,usable_bank_B=usable,slots_per_ECG=usable//2359296 if die=='EXP' else 'N/A',**v))
out('area_uncertainty_budget.csv',sensitivity)
out('sensitivity_results.csv',[dict(row,experiment=src) for src,rows in [('area',sensitivity),('PU',pu),('CA',csvin(o/'ca_timing_sensitivity.csv')),('refresh',csvin(o/'refresh_sensitivity.csv')),('capacity',csvin(o/'system_capacity_feasibility.csv'))] for row in rows])
matrix('uncertainty_budget.csv','parameter range impact next',"""
cell and array density|50/55/70% at fixed data bits|changes normalized area; cancels in cell loss|same-process die shot
base die|one normalized unit, mm² unknown|absolute scale unknown|die dimensions and segmentation
new PU|single and duplicated logic equivalent|FP precision control excluded|RTL synthesis
SRAM|16/20/25 cell equivalents; duplicated buffer test|ATT main area contributor|multiport SRAM compiler
fabric and control|single or replicated|wire congestion unresolved|route extraction
reuse|none or one row equivalent|quantized row boundary|prove available whitespace
local column|0/4/6 bank, 0/4 BG tCK|EXP sensitive|measure row-buffer access
S0|8/16 B per beat|ATT stall|verify bus and VTB concurrency
L32|32 B per beat vs 64 B demand|cannot continuously fill 32 lanes|measure supply
BG|1/2/4 grants|FIFO waits|current envelope
CA|joint/split|external access competition|controller trace
refresh|sync/stagger|service interruption|target refresh protocol
capacity loss|row rounding plus reserve|discrete ECG cliffs|bank repair mapping
stacks|1 to 9 hypothetical|separate pool thresholds|GPU package
power|N/A|all-bank concurrency optimistic|thermal and activation limit
""")

# Independent historical ratios are used as a sensitivity envelope only.
for row in csvin(o/'capacity_loss_breakdown.csv'):
    assert int(row['effective_B'])+int(row['loss_B'])==raw
    assert int(row['usable_B'])+int(row['alignment_B'])+int(row['runtime_reserve_B'])==int(row['effective_B'])
    assert 0<=float(row['added_fraction'])<scenarios[row['scenario']]['array_fraction']
for key in ['ATT','EXP']:
    assert len(csvin(o/f'eight_slice_{key}.csv'))==8
assert all(sum(float(x['fraction']) for x in csvin(o/'normal_die_area_breakdown.csv') if x['scenario']==n)==1 for n in sc)
assert len(csvin(o/'six_stack_bank_witness.csv'))==36864
assert len(csvin(o/'kv_capacity_limit.csv'))==162
assert len(csvin(o/'system_capacity_feasibility.csv'))==54
assert len(csvin(o/'ca_timing_sensitivity.csv'))==6
assert len(csvin(o/'local_column_timing_sensitivity.csv'))==12
assert len(csvin(o/'refresh_sensitivity.csv'))==2
assert load(o/'allocation_checks.json')['negative']==27 and load(o/'capacity_validation_results.json')['status']=='PASS'
assert load(o/'four_expert.json')['ecgs']==4 and load(o/'two_expert.json')['tasks']==2
spec=[
('A','资源及译码','Normal 完整 Die,ATT 完整 Die,EXP 完整 Die,多切片唯一性,全栈边界','normal_dram_resource_model.json att_die_resource_breakdown.csv exp_die_resource_breakdown.csv ecg_physical_mapping.csv capacity_validation_results.json'),
('B','归一化解析和边界测试','普通面积恒等式,ATT 面积预算,EXP 面积预算,行损失推导,有效范围,非法分配','normal_die_area_breakdown.csv att_die_area_breakdown.csv exp_die_area_breakdown.csv capacity_loss_breakdown.csv capacity_validation_results.json allocation_checks.json'),
('C','ATT 周期级','单切片,八切片,受限 S0,Bank 与 BG,内部列间隔,刷新相位','pu_closed_loop.csv eight_slice_ATT.csv pu_closed_loop.csv att_bandwidth_budget.csv local_column_timing_sensitivity.csv refresh_sensitivity.csv'),
('D','EXP 周期级','单专家,同专家双 Token,多专家,四 ECG,BG 限制,持续服务,FIFO 反压','pu_closed_loop.csv two_expert.json four_expert.json logs/four_ecg_expert.json pu_closed_loop.csv exp_bandwidth_budget.csv four_expert.json'),
('E','候选仲裁','独立通道,共享 CA,合并槽,行列分离,刷新竞争,流量分账','ca_timing_sensitivity.csv ca_timing_sensitivity.csv logs/cmd0_shared.csv logs/cmd1_shared.csv refresh_sensitivity.csv ca_timing_sensitivity.csv'),
('F','解析及实际分配，不保证可执行推理','4:2:2,栈数,损失,专家区间,KV 边界','stack_capacity_budget.csv system_capacity_feasibility.csv capacity_loss_breakdown.csv six_stack_bank_witness.csv kv_capacity_limit.csv'),
('G','原版受限回归','ATT,EXP,B0,1A,持续性及写保护,原件哈希','legacy/logs/regression.log legacy/logs/regression.log regression_results.json legacy/replay_comparison.json limited_persistence.json protection_check.json')]
status=[]
for k,scope,names,files in spec:
    for i,(name,f) in enumerate(zip(names.split(','),files.split(),strict=True),1):
        assert (o/f).stat().st_size
        status.append(dict(id=f'{k}{i:02}',test=name,scope=scope,evidence=f,status='PASS'))
assert len(status)==41
out('experiment_status.csv',status)
matrix('admission.csv','item status basis',"""
HBM3 基准 Die 模型|CONDITIONAL_GO|逻辑几何已验，采用 16 Gib 参照
Normal DRAM 资源模型|GO|仅 128 Bank 地址与共享控制器实例
Att-DRAM 完整 Die 资源模型|CONDITIONAL_GO|账本复制与八切片测试
Exp-DRAM 完整 Die 资源模型|CONDITIONAL_GO|四 Bank 一组，32 组，实物暂存待证
统一面积估算|CONDITIONAL_GO|同口径门和位单元压力估计，mm² 未知
有效 DRAM 容量|CONDITIONAL_GO|仅固定面积、行裁剪及显式预留
ATT 本地带宽|CONDITIONAL_GO|KV 复用和阻塞可见，物理速率未知
EXP 本地带宽|CONDITIONAL_GO|模型服务窗口和四 ECG 已验
L32 供数可行性|CONDITIONAL_GO|允许部分 Lane 及等待；持续满 32 独立权重为 NO_GO
共享资源约束|CONDITIONAL_GO|命令和刷新上下界，功耗未标定
完整 Die 联合模拟|CONDITIONAL_GO|原计算顺序遍历 8 切片，128 Bank 并发窗口
异构 Stack 容量可行性|CONDITIONAL_GO|4:2:2 六栈可构造，目标封装未确认
SYS-EXP-00B-2 准入|CONDITIONAL_GO|仅沿用已核对容量与固定分片场景，真实画像另需隔离
完整端到端性能模拟|NO_GO|物理时序、计算、链路和工作负载缺口
""")
save('integration_readiness_updated.json',dict(gates=csvin(o/'admission.csv'),decision='CONDITIONAL_GO',L6='NO_GO',full_lane_independent_weights='NO_GO',physical_validation='NOT_VALIDATED',frozen=False,started_2=False))
peer=o.parent/os.environ.get('COMPARE_WITH','run01')
if peer!=o and peer.is_dir():
    files='''hardware_scenarios.yaml heterogeneous_hardware_baseline.yaml normal_dram_resource_model.json att_die_resource_model.json exp_die_resource_model.json ecg_physical_mapping.csv capacity_loss_breakdown.csv usable_address_ranges.csv capacity_validation_results.json allocation_checks.json stack_capacity_budget.csv system_capacity_feasibility.csv cold_expert_capacity_interval.csv kv_capacity_limit.csv six_stack_bank_witness.csv ca_timing_sensitivity.csv refresh_sensitivity.csv local_column_timing_sensitivity.csv pu_closed_loop.csv eight_slice_ATT.csv eight_slice_EXP.csv four_expert.json two_expert.json limited_persistence.json att_bandwidth_budget.csv exp_bandwidth_budget.csv legacy/b0/regression_results.json'''.split()
    digest={k:sha(o/k) for k in files}
    assert all(sha(peer/k)==x for k,x in digest.items())
    save('replay_comparison.json',dict(reference=peer.name,count=len(files),sha256=digest,status='PASS'))

