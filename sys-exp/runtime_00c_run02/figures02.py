from common02 import *
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from fontTools.ttLib import TTFont
for weight in ["Regular","Bold"]:
 font=TMP/("SC-"+weight+".otf")
 TTFont("/usr/share/fonts/opentype/noto/NotoSansCJK-"+weight+".ttc",fontNumber=2).save(font)
 font_manager.fontManager.addfont(font)
mpl.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
folder=Q/'figures';folder.mkdir(exist_ok=True)
ink='#152e45';blue='#24689b';teal='#00796e';orange='#bc592c';gray='#506773';pale='#f0f5f7'
def chart(i,title,note):
 global fig,ax,num
 num=i;fig=plt.figure(figsize=(11,5.7),dpi=130)
 fig.text(.055,.915,f'SYS-EXP-00C    /    RUN 02     •     {i:02}',color=teal,weight='bold',size=11)
 fig.text(.055,.815,title,weight='bold',color=ink,size=20)
 fig.text(.055,.045,note,color=gray,size=10)
 ax=fig.add_axes([.19,.18,.75,.56])
 ax.tick_params(length=0,labelcolor=ink,pad=8)
 ax.set_axisbelow(True)
def done():
 fig.savefig(folder/f'{num:02}.png',facecolor='white');plt.close(fig)
def grid(headers,body,cols,color=None):
 ax.set_position([.055,.13,.89,.625]);ax.axis('off')
 tb=ax.table(cellText=body,colLabels=headers,bbox=[0,0,1,1],cellLoc='left',colLoc='left',colWidths=cols)
 tb.auto_set_font_size(False);tb.set_fontsize(11)
 for (i,k),cell in tb.get_celld().items():
  cell.set_edgecolor('white');cell.set_facecolor(ink if not i else 'white' if i%2==0 else pale)
  cell.get_text().set_color('white' if not i else (color(i,k,body[i-1][k]) if color else ink))
  if not i:cell.get_text().set_weight('bold')
def bars(labels,x,colors,fmt,xlabel,log=False):
 if log:ax.set_xscale('log');ax.set_xlim(100,max(x)*3.5)
 else:ax.set_xlim(0,max(x)*1.25)
 ax.barh(labels,x,color=colors,height=.58);ax.invert_yaxis()
 ax.set_xlabel(xlabel,color=gray,size=10,labelpad=6)
 ax.grid(axis='x',color='#dce7eb')
 for i,v in enumerate(x):ax.text(v*1.08 if log else v+max(x)*.02,i,fmt(v),va='center',color=ink,weight='bold')
def run():
 chart(1,'EXP 分片降低了单次驻留需求，端口仍待验证','E1 排除专用 Gather 后，四个 BG 的数据分区合计 8,192 B。E2 以两个 512 B 分区计，控制信息占 96 B。')
 bars(['run01 · 16 行','E1 · 单行复用','E2 · 两槽预留','E2 · 输入峰值','E2 · 返回峰值'],[197632,8288,1024,608,352],[gray,orange,blue,teal,teal],lambda v:f'{v:,} B','字节数（对数刻度）',True)
 done()
 chart(2,'原生 EXP 单行的输入释放与输出归集','K1-00  第 0 层  专家 35  首行。线段为各 Bank 的首末活动范围，段内包含等待。外部 ACK 没有映射到本地回调。')
 mac=data('native_mac_lifetime');i0=data('native_I0');collection=[r for r in data('native_gather') if r['operation']=='output_collection']
 for y,name in enumerate(['I0 占用','Gate','Up','Down','输出归集']):
  if y==4:
   for r in collection:ax.vlines(int(r['end_cycle'])/1000,y-.32,y+.32,color=orange,lw=1.4)
  else:
   for b in range(4):
    if not y:l,h=[int(x['cycle']) for x in i0 if int(x['bank_id'])==b and x['event']!='input_reserved']
    else:
     a=next(r for r in mac if r['op']==name and int(r['bank'])==b);l,h=int(a['first']),int(a['last'])
    ax.barh(y+(b-1.5)*.17,(h-l)/1000,left=l/1000,height=.13,color=[teal,blue,blue,ink][y])
 ax.set_yticks(range(5),['I0 已提交','Gate','Up','Down','32 次归集']);ax.invert_yaxis();ax.grid(axis='x',color=pale);ax.set_xlabel('本地 PU 周期（千）',fontsize=10);done()
 chart(3,'ATT 的本地存储与跨阶段保留条件','Q 按原生复制方式估算。输出需求仅针对所有结果必须等到图中返回节点才发送的情况。')
 grid(['资源','现有容量','候选需求或检查','外部绑定'],[['KV Page','16,384 B / 页','512 次 32 B 写入与回读','入口未证实'],['Query RF','4,096 B / Bank','K5、K6 同时保留需 8,192 B','超出容量'],['VTB','4,096 B / Bank','V 尾块，切换前排空','专用'],['Descriptor','131,072 B / Slice','最大占用 18,272 B','专用'],['PCH 输出','2 × 512 B','单 Context 完整结果 16,384 B','缺 ACK 保持'],['BG / SRNU','分布式状态','Softmax、归并和请求保持原用途','不可挪用']],[.18,.23,.4,.19]);done()
 chart(4,'2,226 行调用在 GPU 侧排队，端点一次批准一行','单信用是协议测试条件。GPU 仅按需生成描述符，原位保留未发送的数据和索引。')
 h=data('exp_endpoint_high_watermark')
 grid(['指标','K1-00 · L0 E35','K6-00 · L31 E26'],[[label]+[f"{int(r[k]):,}" for r in h] for k,label in [('gpu_pending_peak','GPU 待发峰值（行）'),('approved_peak','已批准峰值（行）'),('ecg_wait_peak','ECG 等待峰值（行）'),('inflight_peak','在途峰值（片）'),('endpoint_peak_B','端点驻留峰值（B）'),('retries','窗口满重试（次）'),('acks','最终确认（行）'),('final_occupied_B','收尾驻留（B）')]],[.44,.28,.28]);done()
 chart(5,'详细模式与加速模式的 70 个完成时刻逐项相等','同一输入、同一时间单位。另核对访问数、MAC、顺序、资源计数和可观测结束状态。')
 val=data('fast_mode_validation')
 ax.set_position([.105,.2,.83,.51])
 for k,c in zip(['K1-46','K6-prefix','K3-ATT','mixed'],[blue,orange,teal,ink]):
  pairs=[(i+1,int(x['abs_error_ps'])) for i,x in enumerate(val) if x['case']==k];a,b=zip(*pairs)
  ax.scatter(a,b,label=f'{k}  ({len(a)})',s=25,color=c)
 ax.set_ylim(-1,1);ax.set_yticks([-1,0,1]);ax.set_ylabel('时刻差（ps）');ax.set_xlabel('对照记录编号');ax.grid(axis='y',color=pale)
 ax.legend(ncol=4,loc='upper center',frameon=False,fontsize=10);done()
 chart(6,'模拟器墙钟加速集中在跨语言轮询密集的任务','加速倍数为同组详细模式墙钟除以快速模式墙钟。仅反映主机执行成本。')
 a=data('simulator_wallclock_speedup')
 bars(['EXP · K1 46 行','EXP · K6 前 2 行','ATT · K3 诊断','混合访存诊断'],[float(r['host_speedup']) for r in a],[blue,blue,teal,teal],lambda v:f'{v:.2f} ×','墙钟加速倍数');ax.axvline(1,ls=':',color=gray);done()
 chart(7,'GPU 仍有 253,016 次调用没有可用时延','全 60 批共 2,377,565 次调用。覆盖率按调用数统计，无法推断已覆盖的时间占比。')
 vals=list(j('gpu_timing_closure_readiness')['counts'].values())
 bars(['精确查表','原模型插值','不支持','受阻'],vals,[teal,blue,orange,orange],lambda v:f'{v:,}  ({100*v/sum(vals):.1f}%)','GPU 调用次数');done()
 chart(8,'六批已做功能回放，完整时序均受阻','仅展示覆盖范围。缺少时延值的批次不绘制时延、吞吐或资源利用率。')
 grid(['Batch','任务节点','专家行','缺计时调用','功能回放','完整计时'],[[r['batch'],f"{int(r['nodes']):,}",f"{int(r['scattered']):,}",f"{int(r['missing_gpu_calls']):,}",'协议通过','受阻'] for r in data('functional_batches_v2')],[.15,.15,.18,.17,.17,.18],lambda i,k,v:orange if k==5 else teal if k==4 else ink);done()
 chart(9,'Normal DRAM 的最小 Prefill 余量出现在 K6','参考场景。K6 再扣除 1,168,588,800 B 聚合压力后剩余 561,512,448 B。此余量不能用于补足 PIM 端点。')
 rr=[r for r in data('runtime_buffer_high_watermark_v2') if r['scenario']=='reference' and r['level']=='domain' and r['case'].endswith('Prefill') and r['kind']=='Normal']
 bars([r['case'][:2] for r in rr],[int(r['remaining_B'])/1e9 for r in rr],[blue]*5+[teal],lambda v:f'{v:.3f} GB','可用余量（十进制 GB）');done()
 chart(10,'九项准入中，只有局部加速模式获得有条件准入','本轮未修改硬件候选或冻结状态。完整系统功能、条件计时和论文性能分别判定。')
 names=['EXP 端点容量','ATT 端点容量','完整系统功能','快速模拟','完整条件时序','功能级冻结','条件时序冻结','正式性能评估','PIPE-EXP 实施']
 why=['输入广播和外部握手','跨 Context 暂存和输出保持','物理端点尚未绑定','仅限已对照的局部场景','端点与 GPU 参数缺失','实际资源条件未满足','完整计时批次数为 0','标定与独立验证不足','基础系统尚未冻结']
 grid(['验收项','结论','主要依据'],[[n,x['decision'],s] for n,x,s in zip(names,j('acceptance_v2').values(),why,strict=True)],[.3,.28,.42],lambda i,k,v:(teal if i==4 else orange) if k==1 else ink);done()
if __name__=='__main__':run()
