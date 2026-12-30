from common02 import *
def run():
 b=rows(Z/'att_die_resource_breakdown.csv')
 keep=[dict(**x,binding={'vtb':'V tail only, drain before context switch','query_rf':'internal replicated Q only','output_B':'2 heads until output.0 completes','descriptor table':'KV context offsets only','migration staging':'excluded, no port lease'}.get(x['component'],'reserved by ATT'),external_port='MISSING') for x in b if int(x['storage_B'])]
 write('att_endpoint_storage_binding.csv',keep)
 sizes={r['component']:int(r['bytes_each']) for r in keep}
 assert sizes['vtb']==sizes['query_rf']==4096 and sizes['output_B']==1024 and sizes['descriptor table']==131072
 records=j('native_contexts')['records'];q=data('att_queries');out=data('att_output_events')
 assert len(records)==4 and all(r['RAW']==544 and r['strategy']=='Extended-M6' and r['case']=='S0' for r in records)
 groups=[]
 for ep in sorted({x['epoch'] for x in q},key=int):
  query=[x for x in q if x['epoch']==ep]
  assert len({x['bank'] for x in query})==len(query)==8 and all(int(x['bytes'])==2048 for x in query)
  assert sorted(int(x['base']) for x in query)==[0,0,8,8,16,16,24,24]
  spans=[]
  for h in range(32):
   r={x['event']:int(x['cycle']) for x in out if x['epoch']==ep and int(x['head'])==h}
   a,b,c=[r[k] for k in ['NORMALIZATION_START','NORMALIZATION_COMPLETE','FINAL_OUTPUT_READY']]
   assert a<b<c;spans.extend([(a,1),(c,-1)])
  n=peak=0
  for t,i in sorted(spans):
   n+=i;peak=max(peak,n);assert 0<=n<=2
  assert n==0
  groups.append(dict(epoch=ep,heads=32,local_peak_slots=peak,logical_Q_B=8192,internal_Q_B=16384,VTB_drain='PASS'))
 assert len(groups)==4
 save('att_output_fragment_tests.json',dict(local='PASS',epochs=groups,FP32_head_B=512,release='output.0 done immediately calls out.put; no downstream hold',slow_consumer='NOT_BOUND',source='att_dram/reduction/units.py:215-234'))
 save('att_endpoint_storage_audit.json',dict(architecture='Layout D / Extended-M6 / S0 16 B per beat, one stream / single active context',sources=['1B/att_die_resource_breakdown.csv','att_dram/integrated/model.py:65-73','att_dram/reduction/units.py','att_dram/integrated/execution.py','native_contexts.json'],KV='16 KiB page per block and KV head, 32 B versioned lines, no extra packet buffer',reserved='BG softmax, R0/SRNU state, merge requests, tags, VTB, descriptor and migration resources remain dedicated',address='DRAM in FINAL kv_cache_mapping; descriptor offsets in kv_context_mapping; RF ports local only',software='Python histories, dictionaries, tracing and pending objects have no backing SRAM'))
 save('att_endpoint_capacity_validation.json',dict(decision='NO_GO',A1='local page write/read PASS. external 32 B handoff, header and arbitration unknown',A2='separate Q 4x2048 B, K and V 32x32 B each. Native unicast and append pass locally. No incoming DMA port, duplicated Q delivery or Q retention across same-slice contexts demonstrated',A3='local 32x512 B PASS. No external ACK retention, no proven full staging at graph barrier',header_B=32,hardware_window=None,full_output_payload_gap_if_only_PCH_B=15360,unbound_run01_B=16384))
if __name__=='__main__':run()
