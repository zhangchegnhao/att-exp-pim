from waves import *
from itertools import groupby
def run():
 rows0=data('bus_fast');result=[]
 for (g,c),rs in groupby(rows0,key=lambda x:(x['group'],x['case'])):
  z=list(rs);cfg=LINK['reference'];n=2 if c=='normal' else (8 if g=='G' else 4)
  depth=cfg['gpu_depth'] if g=='G' else cfg['channel_depth']
  t=0;pending=[];rejected=0;cursor=0;ck=fees('ATT',512,'reference')[0]
  def issue():
   nonlocal rejected,cursor
   if len(pending)>=depth:rejected+=1;return
   a=max(t,pending[-1] if pending else 0);end=a+ck;pending.append(end)
   r=z[cursor];assert (cursor,t,a,end,a-t)==tuple(int(r[k]) for k in ['uid','arrival_ps','start_ps','finish_ps','queue_ps'])
   cursor+=1
  for i in range(n):issue()
  if n>=4:issue()
  t=ck+(256000 if c=='late' else 0)
  if n>=4:issue()
  pending=[x for x in pending if x>t]
  if n>=4:issue()
  assert cursor==len(z)
  test=next(x for x in j('stress_fast') if x['group']==g and x['case']==c)
  assert rejected==test['rejections']
  result.append(dict(group=g,case=c,scope='B3 isolated finite FIFO',native_admitted=len(z),model_admitted=cursor,native_rejects=test['rejections'],model_rejects=rejected,queue_abs_ps=0,completion_abs_ps=0,status='PASS'))
 for x in j('stress_fast'):
  if x['group'] in 'GH':continue
  result.append(dict(group=x['group'],case=x['case'],scope='physical requests only',native_admitted=sum(i['completed'] for i in x['intervals']),native_rejects=sum(i['rejected'] for i in x['intervals']),native_queue_to_issue_sum_ps=sum(i['queue_to_issue_ps'] for i in x['intervals']),status='BLOCKED_L3_BANK_QUEUE'))
 write('competition_validation.csv',result)
 r=data('concurrent_model_validation');wave=[]
 for (seq,no),xs in groupby(r,key=lambda x:(x['sequence'],x['wave'])):
  a=list(xs);x=a[0]
  def number(h,k):return int(x[h+'_'+k])
  def delta(h):return number(h,'wave_end')-number(h,'origin')
  rank='single'
  if len(a)==2:
   dn,dm=[number(h,'end')-int(a[1][h+'_end']) for h in ['native','model']]
   rank='tie_split' if not dn and dm else 'inverted' if dn*dm<0 else 'preserved'
  wave.append(dict(sequence=seq,wave=no,split=x['split'],op=x['op'],width=len(a),native_ps=delta('native'),model_ps=delta('model'),core_order=rank,release_order='preserved',barrier_pct=abs(delta('model')/delta('native')-1)*100))
 write('wave_validation.csv',wave)
 blind=[x for x in wave if x['split']=='blind']
 stats=summary([x['barrier_pct'] for x in blind]);assert stats['mean']<=5 and stats['p95']<=10
 save('wave_metrics.json',dict(blind=stats,EXP_pairs=Counter(x['core_order'] for x in blind if x['op']=='EXP'),additional=j('extra_validation')))
 status={'SYS_EXP_FUNCTIONAL_BASE_FROZEN':'GO','STRICT_BLOCKING_EXPLORATORY_BASE_FROZEN':'GO','NATIVE_HARDWARE_PARALLELISM_VALIDATED':'CONDITIONAL_GO','CONCURRENT_TIMING_MODEL_READINESS':'NO_GO','B1_NON_PIPELINED_BASELINE_READINESS':'CONDITIONAL_GO','REAL_SYSTEM_BOTTLENECK_IDENTIFIED':'CONDITIONAL_GO','PIPELINE_OPPORTUNITY_VALIDATED':'NO_GO','PIPE_EXP_MECHANISM_DESIGN_READINESS':'NO_GO','FORMAL_PERFORMANCE_READINESS':'NO_GO'}
 save('integration_readiness.json',status)
 gaps=rows(FZ/'remaining_validation_gaps.csv')
 for x in gaps:
  if x['gap']=='共享资源重叠':x.update(status='RESTRICTED',resolution='双通道同类 PU 固定汇合已验。相异 PU、异步队列及不同请求释放未通过',evidence='concurrent_model_error_report.md')
  else:x['evidence']='../../../freezes/Hetero-PIM-Base-v1/run03/'+x['evidence']
 gaps.extend([dict(gap=k,status='BLOCKED',impact=i,resolution=r,evidence=e) for k,i,r,e in [('EXP 完成次序','先完成先服务','增加不同时相和长尾留出，逐对验证并列、倒序与相关性','wave_validation.csv'),('同通道双 PU','共享资源','同域双 PU 闭环和逐命令 CA、BG、刷新归因','controller_fast.csv'),('跨请求可发射性','流水线动机','混合组与 KV 工作区完整生命周期和真实就绪证据','distinct_request_witnesses.csv'),('GPU Bank 竞争','物理访存归因','按需验证量化访存和 Mode A 去重，维持 Mode B 禁入','pipeline_design_requirements.md')]])
 write('remaining_gaps.csv',gaps)
if __name__=='__main__':run()
