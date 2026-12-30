from util_final import *
import statistics
import gpu_data_importer,gpu_adapter as ga
from framework import EventEngine
def run():
 gpu_data_importer.convert(D,R/'original_matrix')
 data=rows(D/'gpu_operator_measurements.csv');design=rows(D/'gpu_operator_benchmark_matrix.csv')
 src=read(D/'gpu_measurement_environment.json');env=read(D/'gpu_environment_manifest.json');post=read(D/'post_environment.json')
 assert sha(H/'gpu_operator_benchmark_matrix.csv')==src['matrix_digest']==sha(D/'original/gpu_operator_benchmark_matrix.csv')
 assert len(design)==962 and design[:770]==rows(H/'gpu_operator_benchmark_matrix.csv')
 by={x['point']:x for x in design}; raw=defaultdict(list)
 for x in lines(D/'gpu_measurement_raw.jsonl'):raw[x['point'],x['cache']].append(x)
 assert set(raw)==set(itertools.product(by,['steady','eviction_proxy'])) and len(data)==len(raw)==1924
 assert len({(x['point'],x['cache']) for x in data})==len(data)
 assert src['gpu']==env['device']=='NVIDIA A100-SXM4-80GB'
 trans=next(x['version'] for x in read(D/'package_versions.json') if x['name']=='transformers')
 save('a100_gpu_compute_reference.yaml',dict(device=src['gpu'],driver=src['driver'],runtime=env['cuda_runtime'],cuda_build=env['cuda_build'],torch=env['torch'],transformers=trans,run_id=env['run_id'],model=read(D/'workload_schema.json')['protocol']['model'],precision='BF16',scope='single GPU only'))
 evidence=[];clocks=[];pids=set()
 for r in data:
  k=r['point'],r['cache'];samples=sorted(raw[k],key=lambda x:x['iteration'])
  assert [x['iteration'] for x in samples]==list(range(100)) and r['gpu_device']==src['gpu']
  assert all(r[a]==v for a,v in by[k[0]].items())
  for p in ['before','after']:
   snap=json.loads(r[p]);clocks.append(snap['sm']);pids.update(u[0] for u in snap['processes'])
  assert statistics.median(x['host_until_sync_ns'] for x in samples)==float(r['host_median_ns'])
  v=[x['event_ns'] for x in samples]
  if r['measurement_status']=='HOST_ONLY':assert set(v)=={None} and not r['median_latency_ns'] and r['operator_name']=='SyncProbe'
  else:
   assert r['measurement_status']=='MEASURED' and min(v)>0 and json.loads(r['kernel_names'])
   assert statistics.median(v)==float(r['median_latency_ns']) and math.isclose(np.quantile(v,.95),float(r['p95_latency_ns']),rel_tol=1e-12)
  evidence.append({a:r[a] for a in 'point cache operator_name phase dtype kernel_implementation tensor_shapes split mode measurement_status median_latency_ns p95_latency_ns host_median_ns'.split()})
 assert len(pids)==1
 write('gpu_latency_evidence_register.csv',evidence)
 model=ga.GPUModel(data,reviewed=True)
 assert model.train==rows(D/'gpu_latency_lookup_table.csv')
 for name,out in [('gpu_latency_lookup_table.csv','gpu_latency_lookup_table_imported.csv'),('gpu_operator_latency_model.json','gpu_latency_model_imported.json')]:shutil.copyfile(D/name,R/out)
 errors=read(D/'gpu_operator_latency_model.json')['metrics'];valid=rows(D/'gpu_model_validation.csv')
 for k,m in errors.items():
  group=[x for x in valid if x['model']==k];assert len(group)==m['n']
  stats=ga.summarize([{j:float(x[j]) for j in ['relative_error','absolute_error_ns']} for x in group])
  for name,v in stats.items():assert math.isclose(v,m[name],rel_tol=1e-12)
  for x in group:assert math.isclose(abs(float(x['predicted_ns'])/float(x['actual_ns'])-1),float(x['relative_error']),abs_tol=1e-12)
 save('gpu_model_error_limits.json',dict(validation=errors,scope='exported independent holdout, not confidence intervals'))
 save('gpu_model_selection.yaml',dict(A='reviewed train only',B='same signature and adjacent measured train m, no extrapolation',C='analysis only',cache='steady',sensitivity='eviction_proxy separate',mode='A inclusive',holdout='never promoted'))
 save('gpu_measurement_coverage.json',dict(base=770,base_cache_pairs=1540,expanded=len(design),measurements=len(data),lookup=len(model.lut),status=Counter(x['measurement_status'] for x in data),dtype=Counter(x['dtype'] for x in data),split=Counter(x['split'] for x in data),cache=Counter(x['cache'] for x in data)))
 save('a100_operator_measurement_manifest.json',dict(start=src,end=post,sm_MHz=[min(clocks),max(clocks)],process_count=len(pids),review=read(D/'gpu_raw_review.json'),files={p.name:sha(p) for p in sorted(D.glob('gpu_*')) if p.is_file()}))
 engine=EventEngine(['GPU'],'MODE_A_REVIEWED')
 for i,r in enumerate(model.train[:2]):engine.issue(str(i),model.command(r),[str(i-1)] if i else [],['R01104'],0,0)
 assert len(engine.events)==2
 save('gpu_import_schema_validation.json',dict(status='PASS',cuda_and_host_raw_samples=sum(map(len,raw.values())),exact_medians=len(data),lookup_match=True,original_importer_rows=len(rows(R/'original_matrix/gpu_operator_measurements.csv')),adapter_engine_events=len(engine.events),scope='independent measured GPU operations only'))
 refs=rows(D/'gpu_only_reference.csv');assert len(refs)==6 and round(float(refs[0]['ttft_ms']),1)==9042.8
 write('gpu_only_reference_imported.csv',[dict(**r,grade='REFERENCE_ONLY',scope='first unheated forward' if i==0 else 'single batch') for i,r in enumerate(refs)])
 save('gpu_only_reference_limitations.json',dict(status='REFERENCE_ONLY',batches_per_case=1,K1='first forward after loading, no warmup',K1_original_ms=refs[0]['ttft_ms'],speedup_allowed=False))
if __name__=='__main__':run()
