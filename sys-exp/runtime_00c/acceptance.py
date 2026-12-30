from cutil import *
import platform
before=Q/'before';after=Q/'after';root=TMP/'repeat'
protection={k.name:sha(k) for k in before.iterdir()}
assert protection=={k.name:sha(k) for k in after.iterdir()}==j('historical_source_protection')['files']
save('source_protection_final.json',dict(status='PASS',hashes=protection,scope=j('historical_source_protection'),counts={p:len((before/p).read_text().splitlines()) for p in ['history.sha256','files.sha256','status']},before_after_equal=True))
m={}
for f in sorted(root.rglob('*')):
 if not f.is_file() or f.suffix not in ('.json','.csv') or f.name=='regression_results.json' or 'logs' in f.parts:continue
 name=str(f.relative_to(root));assert sha(f)==sha(Q/name),name
 m[name]=sha(f)
required='multi_stack_timing_validation.json global_clock_validation.json communication_runtime_tests.json native_append_barrier.json exp_backpressure_tests.json precision_conversion_tests.json gpu_latency_lookup_table_final.csv functional_steps.json runtime_bank_watermarks.csv double_counting_validation.json joint_fixture.json native_six_stack_dispatch.json negative_runtime_tests.json'.split()
assert set(required)<=m.keys() and len(m)>=75
save('deterministic_reproduction.json',dict(status='PASS',matches=len(m),sha256=m,method='independent processes and output directory; same verified inputs and rebuilt native library, distinct domain instances. Excludes copied configuration, history results, host logs, figures and presentation.',native_sha=sha(TMP/'build/rebuild/regression/bridge/ramulator_bridge/libdie.so')))
reg=j('regression_results');assert reg['status']=='PASS' and reg['FINAL']==135
for k in ['dependency_validation','system_deadlock_validation','full_system_execution_validation','runtime_bank_capacity_validation','negative_runtime_tests','joint_fixture','native_six_stack_dispatch','native_append_barrier','double_counting_validation']:assert j(k)['status']=='PASS'
assert j('gpu_latency_coverage_final')['missing_calls']>0 and j('runtime_bank_capacity_validation')['EXP_unfunded_B']>0
levels=dict(FULL_SYSTEM_FUNCTIONAL_EXECUTION='CONDITIONAL_GO',FULL_SYSTEM_CONDITIONAL_TIMING_EXECUTION='NO_GO',FUNCTIONAL_BASE_FREEZE='NO_GO',CONDITIONAL_TIMING_BASE_FREEZE='NO_GO',FORMAL_PERFORMANCE_READINESS='NO_GO',PIPE_EXP_IMPLEMENTATION_READINESS='NO_GO')
save('functional_freeze_readiness.json',dict(decision=levels['FUNCTIONAL_BASE_FREEZE'],trace_execution=levels['FULL_SYSTEM_FUNCTIONAL_EXECUTION'],passed=['six untimed batches','60 graph audits','native local probes','DRAM placements','two-pass regression'],blocked=['ATT endpoint binding','EXP bounded window storage'],review_required=True))
save('timing_freeze_readiness.json',dict(decision=levels['CONDITIONAL_TIMING_BASE_FREEZE'],complete_batches=0,blocked=['GPU symbols and layout conversion','missing full state-dependent PU timing','endpoint buffering and arbitration'],scope='PARTIAL_KNOWN_TIMING + SYMBOLIC_TIMING'))
save('formal_performance_readiness.json',dict(decision=levels['FORMAL_PERFORMANCE_READINESS'],evidence='remaining_gaps_final.csv',numeric='NOT_VALIDATED',speedup=False,PIPE_started=False))
protocol=jf('workload_schema')['protocol']
save('hetero_pim_base_v1.yaml',dict(frozen=False,architecture='Architecture B',clock='SYS-EXP EventEngine',backend='AttAcc modified Ramulator2 HBM3-PIM',GPU='NVIDIA A100-SXM4-80GB',model=protocol['model'],revision=protocol['revision'],precision='BF16',layers=48,stacks=6,dies_per_stack=8,ratio=dict(normal=4,attention=2,expert=2),attention='ATT-EXP-06 Layout D Extended-M6 GQA',expert='Balanced G4 Layout B L32 E3',hot=96,cold=32,schedule='strict_blocking',accounting='Mode A',assumptions=conf('assumptions.yaml'),scenarios=conf('communication_scenarios.yaml'),gates=levels))
matrix=[]
def add(g,k,f,status='PASS'):
 assert (Q/f).is_file(),f
 matrix.append(dict(group=g,test=k,status=status,evidence=f))
for l in '''A|source snapshots|source_protection_final.json
B|native six stacks|multi_stack_timing_validation.json
B|real dispatch locality across stacks|native_six_stack_dispatch.json
C|domain edges|global_clock_validation.json
C|refresh|refresh_and_resource_tests.json
D|A-E endpoints and rejection|communication_runtime_tests.json
D|physical endpoint contention|communication_resource_map.json|NOT_VALIDATED
E|conversion|precision_conversion_tests.json
E|real model output|numeric_validation_evidence_register.json|NOT_VALIDATED
F|resident multi-context|native_append_barrier.json
F|six cases lifecycle|kv_lifecycle_validation.json
G|long call original PU|exp_prefill_execution_tests.json
H|finite credits|exp_backpressure_tests.json
I|GPU key review|gpu_latency_coverage_final.json
I|whole timing coverage|remaining_gpu_timing_gaps.csv|BLOCKED
J|strict dependencies|dependency_validation.json
J|negative cases|negative_runtime_tests.json
K|Mode A|double_counting_validation.json
L|DRAM allocations|runtime_bank_capacity_validation.json
L|EXP simultaneous reservation within 8448 B|runtime_buffer_inventory.csv|FAIL
L|ATT staging backing|runtime_buffer_inventory.csv|BLOCKED
M|prepared input timed subchains|joint_fixture.json
M|K1 layer 6 untimed|single_layer_validation.json
M|continuous layer clock|single_layer_validation.json|BLOCKED
N|K1 functional|functional_batches.csv
O|K3 K5 K2 K4 K6 functional|kv_lifecycle_validation.json
P|60 graphs|task_conservation_report.json
P|remaining 54 functional batches|batch_execution_scope.csv|NOT_VALIDATED
P|complete native batch|batch_execution_scope.csv|BLOCKED
Q|known subset|baseline_timing_results.csv
Q|TTFT TPOT throughput|performance_metric_evidence.json|BLOCKED
R|parameter sweeps|baseline_parameter_sensitivity.csv
S|historical|regression_results.json
S|repeat|deterministic_reproduction.json
T|F|functional_freeze_readiness.json|BLOCKED
T|T|timing_freeze_readiness.json|BLOCKED
T|P|formal_performance_readiness.json|BLOCKED'''.splitlines():add(*l.split('|'))
assert set(x['group'] for x in matrix)==set('ABCDEFGHIJKLMNOPQRST')
write('experiment_status.csv',matrix)
save('experiment_manifest.json',dict(name='SYS-EXP-00C',date='2026-12-29',timezone='Asia/Shanghai',python=platform.python_version(),numpy=np.__version__,head=j('historical_source_protection')['head'],levels=levels,tests=Counter(x['status'] for x in matrix),functional=['K1-00','K3-00','K5-00','K2-00','K4-00','K6-00'],gates='research review pending',timed_batches=[],original_data='offline verified A100 export',exclusions=['no GPU rental','no PIPE','no speedup','no full numeric inference'],sources={p.name:sha(p) for p in sorted(I.iterdir()) if p.is_file()}))
