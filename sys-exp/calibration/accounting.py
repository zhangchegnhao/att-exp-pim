from base3 import *
from gpu_adapter import GPUModel,interpolate,build,features,summarize
from communication_adapter import CommunicationAdapter
build(h,h)
pts=rows(h/'gpu_operator_measurements.csv')
assert len(pts)==1540 and all(x['measurement_status']=='BLOCKED' and not x['median_latency_ns'] for x in pts)
assert get('gpu_operator_latency_model.json')['training']==0
assert reject(GPUModel(pts).predict,pts[0])
assert interpolate({1:4,3:8},2)==6 and reject(interpolate,{1:4,3:8},4)
assert features(next(x for x in pts if x['operator_name']=='Q'))==(2*512*2048*4096,2*(512*2048+2048*4096+512*4096))
# Unitless arithmetic controls. They do not enter any timing capture or calibration file.
assert summarize([dict(relative_error=.25,absolute_error_ns=1)])['MAPE']==25
table('updated_latency_ownership_matrix.csv','event owner excludes',"""GPU inclusive|GPU Mode A|local HBM replay, internal launch gaps
GPU normal memory|included in GPU|separate IDRAM charge
host submission|host observation|addition without distinct timestamps
SDPA|GPU fused|QK mask softmax PV
HotExpert|GPU SwiGLU|Gate Up SiLU Mul Down
gather scatter combine|GPU standalone|same operations inside fused implementation
ATT|ATT Run|KV service and S0 stall
EXP|EXP Die|LRD L32 broadcast all-gather collection
B C D E|communication adapter|separate setup queue sync on same message
A|diagnostic only|GPU inclusive addition
F|disabled|all
system|EventEngine|adding dependent spans a second time""")
table('updated_memory_accounting_matrix.csv','access owner physical_state',"""GPU weight workspace|inclusive|not submitted to DRAM
Normal probe|isolated port0|separate stack-local version
ATT KV|ATT+IDRAM|LRD LWR VTB local only
EXP weight|EXP+IDRAM|FIFO and L32 local only
GPU outward activation|B or D|staging before local use
GPU return|C or E|FP32 before explicit cast
EXP broadcast|Die fabric|no second wire copy
PIM metadata|link control|one burst in sensitivity model
direct EXP read|disabled|no GPU permission""")
doc('gpu_memory_accounting_modes.md',"""# 单一计费责任

选用 Mode A 的完整算子边界。设备事件包含实现内部 kernel、GPU 本地访存及事件之间可能出现的提交空隙。主机提交、同步、Gather、Scatter 与 Combine 单独观测，未证明独立时段前不可将主机墙钟再加到设备事件。Normal 探针隔离，不更新正式 GPU 的 Bank 历史。Mode B 缺请求生成和返回驱动数据，禁止以减法构造。ATT 和 EXP 只记原闭环跨度。Link 的排队由资源可用时间产生，只将服务时长交给 EventEngine。每个消息使用唯一 UID，ACK 和可见性在同一消息完成段内，PIM 本地提交和外部到达分开。""")
class Ledger:
    covers={'GPU':{'NORMAL','HOST_TOTAL'},'SDPA':{'QK','MASK','SOFTMAX','PV'},'FFN':{'GATE','UP','ACT','DOWN'},'EXP':{'LRD','FIFO','BROADCAST','COLLECT'},'ATT':{'KV','S0','VTB'},'LINK':{'SETUP','QUEUE','TRANSFER','SYNC','COMPLETION'}}
    def __init__(self):self.seen=set()
    def charge(self,uid,role):
        slots={(uid,x) for x in self.covers.get(role,{role})}
        if self.seen&slots or role in ('F','SUBTRACT_MEMORY'):raise ValueError('duplicate or forbidden')
        self.seen.update(slots)
for name,domain in [('gpu_dram',['GPU','SDPA','FFN','EXP','ATT']),('communication',['LINK'])]:
    neg=[]
    for parent in domain:
        for child in sorted(Ledger.covers[parent]):
            for a,b in [(parent,child),(child,parent)]:
                test=Ledger();test.charge(1,a);assert reject(test.charge,1,b)
                test.charge(2,b);neg.append([a,b])
    assert reject(test.charge,3,'F') and reject(test.charge,4,'SUBTRACT_MEMORY')
    save(name+'_double_counting_tests.json',dict(status='PASS',conflicting_pairs_rejected=neg,distinct_uid_allowed=True,scope='ledger unit checks only'))
pref=get('prefill_pim_multitoken_validation.json')
assert pref['status']=='PASS' and len(pref['returned'])==16 and get('prefill_gpu_access_validation.json')['P1']=='BLOCKED'
table('prefill_cold_expert_path_comparison.csv','path permission verification missing decision',"""P1|GPU port denied|six EXP addresses rejected|permission staging copy and GEMM timing|BLOCKED
P2|local EXP|synthetic two tokens and four ECGs|native admission, real dispatch, external service|CONDITIONAL_GO_DIAGNOSTIC_ONLY""")
save('prefill_execution_readiness.json',dict(P1='BLOCKED',P2='SYNTHETIC_ONLY',candidate='P2',PREFILL_COLD_EXPERT_EXECUTION='BLOCKED',formal='NO_GO'))
doc('prefill_execution_path_decision.md',"""# 冷专家路径判定

推荐 P2 作为后续核验对象。P1 在六个栈的 EXP 权重位置都被原 Normal 请求口拒绝。当下不存在已批准的 GPU 读权、暂存和提交协议。

P2 在 S0 切片 3 依照原 E3 表重建 16 个驻留位置，核对所有矩阵地址。两个合成 Token 各选 8 项，其中四个专家重复被选。原 Balanced G4、B、L32 供给与 Gate/Up/Down、SiLU/MUL、ECG 互斥和排空均在 1B reference 域重跑。原始时序只跟踪身份。另以同一输出次序进行 CPU 侧 FP16 舍入、FP32 累加的分片与稠密数值对照，恢复位置并传回原构造的权重。不能解释为实物或真实 Prefill 派发。

原等待 deque 没有硬上限。外部夹具只允许 16 个任务，超限拒绝。各 ECG 观察到最多 3 个等待项，权重 FIFO 含预留峰值 256 B，实际有效载荷峰值 32 B。观察到请求队列阻塞，FIFO 满等待计数为零，未证明硬件满载回压。中间 Z 每 Bank 配置 1536 B，端点接收峰值未实测。00C 需验证有限准入与信用返还、真实多 Token 路由、链路完成、数值转换及缓冲峰值。正式路径保持关闭。""")
