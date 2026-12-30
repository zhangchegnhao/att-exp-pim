from util_final import *
import platform,pyarrow
def get(n):return read(R/(n+'.json'))
report_paths=[next(Path(os.environ[k]).glob('SYS*report.md')) for k in ['U','B0','P','Z','O','H']]+[D/'SYS-EXP-GPU_report.md']
hist={str(p):dict(sha256=sha(p),title=p.read_text().splitlines()[0],bytes=p.stat().st_size) for p in report_paths}
source=[S/'simulator/framework.py',S/'hbm_domain/core.py',S/'hbm_domain/att_port.py',S/'hbm_domain/expert_port.py',S/'die_model/simulate.py',J/'prepare.py',J/'weights.py',C/'gpu_adapter.py',C/'communication_adapter.py',C/'accounting.py',Path('expert_die_sim/placement.py'),Path('att_dram/integrated/final.py'),Path('configs/expert_die_v4_phase_b.yaml'),Z/'heterogeneous_hardware_baseline.yaml',O/'static_placement_hardware_config.yaml']
save('historical_artifact_audit.json',dict(reports=hist,precheck_alias='00A -> SYS-EXP-00/audit-01',dependencies={str(p):sha(p) for p in source},paths=sorted(p.name for p in (S/'experiments').iterdir()),head=(R/'before/head').read_text().strip(),initial=(R/'before/status').read_text().splitlines()))
before={p.name:sha(p) for p in (R/'before').iterdir()};after={p.name:sha(p) for p in (R/'after').iterdir()}
assert before==after
save('source_protection_manifest.json',dict(before=before,after=after,scope='original Git working files except .git .venv __pycache__, previous SYS-EXP paths, complete export including archives; excludes FINAL and final_integration',inventories=['files.sha256','prior.sha256']))
save('protection_check.json',dict(status='PASS',files=sum(len((R/'before'/p).read_text().splitlines()) for p in ['files.sha256','prior.sha256']),head=(R/'after/head').read_text().strip(),historical_manifests=6,changed=[],approval_changed=False))
save('input_dependencies.json',dict(python=platform.python_version(),numpy=np.__version__,pyarrow=pyarrow.__version__,arrow_site=os.environ['ARROW_SITE'],paths={k:os.environ[k] for k in 'S U B0 P Z O H J C G D'.split()},repo=str(Path.cwd()),read_only=True,requires=['original local research repository and its historical simulator dependencies','zstd','sha256sum','pdftoppm','CPU torch','matplotlib']))
hashes={a.split('  ',1)[1]:a.split('  ',1)[0] for a in (D/'artifact_checksums.sha256').read_text().splitlines()}
files=sorted(D.glob('results/*/batches/*/*.parquet'));size=sum(p.stat().st_size for p in files)
ext={p.read_text().split()[1]:p.read_text().split()[0] for p in sorted(G.glob('*.sha256'))}
assert len(ext)==2 and all(sha(G/n)==v for n,v in ext.items())
assert len(files)==784 and size==4945574252 and len(hashes)==len((R/'logs/internal').read_text().splitlines())==3786
assert (R/'logs/offline').read_text().startswith('Archive integrity checked')
save('gpu_archive_inventory.json',dict(directory=str(G),entries={p.name:p.stat().st_size if p.is_file() else 'directory' for p in sorted(G.iterdir())},internal_manifest=hashes))
save('gpu_archive_checksum_validation.json',dict(status='PASS',external=ext,internal=len(hashes),internal_manifest=sha(D/'artifact_checksums.sha256'),offline='logs/offline',commands=['sha256sum -c *.sha256','sha256sum -c artifact_checksums.sha256','bash reproduce.sh (no arguments)']))
m=read(D/'experiment_manifest.json');assert m['revision']=='ad44e777bcd18fa416d9da3bd8f70d33ebb85d39' and m['run_id']==G.parent.name
save('gpu_source_manifest.json',dict(source=str(G),extracted=str(D),archive=ext,run={k:m[k] for k in ['model','run_id','revision','device','precision']},entry_points={k:hashes[k] for k in ['profile_importer.py','trace_reader.py','workload_schema.json','gpu_data_importer.py','migration/00B-2/source.json','SYS-EXP-GPU_report.md']}))
save('gpu_data_integrity_report.json',dict(status='PASS',parquet_files=len(files),unique_canonical_bytes=size,evaluation_index_bytes=sum(int(r['bytes']) for r in rows(R/'evaluation_partitions.csv')),split_requests=[1024,64,260],trace=get('router_trace_import_manifest')['phases'],gpu=get('gpu_measurement_coverage'),all_split_bf16_max='weight_scope.csv'))
replay=W/'second';matched={}
for p in sorted(replay.rglob('*')):
 if p.is_file() and 'logs' not in p.parts:
  n=str(p.relative_to(replay));matched[n]=sha(p);assert matched[n]==sha(R/n),n
assert len(matched)>100
save('deterministic_reproduction.json',dict(status='PASS',matched=len(matched),independent_output_root=str(replay),sha256=matched,scope='independent PROFILE, E3, layout, KV, workspace, all evaluation joins, BF16, GPU imports, graphs and coverage. Same verified source. Excludes environment, timing logs and figures.'))
reg=get('history/rebuild/regression_results');assert reg['status']=='PASS' and sum(reg['tests'].values())==460
assert (R/'history/logs/rebuild.log').read_text().strip()=='PASS 66'
checks={}
for n in ['gpu_benchmark_correctness','communication_model_validation','multi_stack_interface_tests','shared_link_validation','gpu_dram_double_counting_tests','communication_double_counting_tests','prefill_pim_multitoken_validation']:
 assert get('history/'+n)['status']=='PASS'
 checks[n]=sha(R/'history'/(n+'.json'))==sha(H/(n+'.json'))
assert all(checks.values()),checks
save('regression_results.json',dict(**{**reg,'log':'history/rebuild/regression/legacy/logs/regression.log'},B2_equal=66,B3_matches=checks,new_checks=len(matched)))
for n in ['updated_memory_accounting_matrix.csv','updated_latency_ownership_matrix.csv']:link('history/'+n,n)
save('gpu_latency_double_counting_tests.json',dict(**get('history/gpu_dram_double_counting_tests'),mode='A',GPU_adapter='gpu_import_schema_validation.json',additional_memory_charge=False))
save('communication_accounting_validation.json',dict(**get('history/communication_double_counting_tests'),link=get('history/communication_model_validation'),basis='ARCHITECTURAL_ASSUMPTION',grade='SENSITIVITY_ONLY',physical='NOT_VALIDATED'))
save('numeric_validation_evidence_register.json',dict(ATT='synthetic CPU and timing history/rebuild/regression/legacy/att_dependency_validation.json',EXP=get('history/prefill_pim_multitoken_validation'),instrumentation=read(D/'instrumentation.json').get('status'),real_activations_weights_outputs='NOT_VALIDATED',real_route='timing only, no numerical model replay'))
save('prefill_cold_expert_readiness.json',dict(P1='BLOCKED',P2='CONDITIONAL_GO local bounded inputs only',PREFILL_COLD_EXPERT_EXECUTION='BLOCKED',missing=['real numeric tensors','credit cap and overflow semantics','endpoint casts, physical link','multi-context service','large fan-out']))
