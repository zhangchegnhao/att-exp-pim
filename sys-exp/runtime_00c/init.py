from cutil import *
src=[Path(os.environ[k]) for k in 'U B0 P Z O H FINAL'.split()]+[SRCGPU]
reports=[next(d.glob('SYS*report.md')) for d in src]
required='integration_readiness_final.json missing_parameters_final.csv gpu_unsupported_shapes.csv gpu_workload_shape_inventory.csv gpu_latency_coverage_by_workload.csv workload_adapter.py workload_schema.json full_model_dependency_validation.json system_address_map.csv cold_expert_placement.csv normal_weight_mapping.csv kv_cache_mapping.csv updated_capacity_validation.json att_real_workload_local_validation.json exp_real_workload_local_validation.json prefill_cold_expert_readiness.json updated_latency_ownership_matrix.csv updated_memory_accounting_matrix.csv'.split()
hashes={str(f):sha(f) for f in reports+[FINAL/x for x in required]+[S/f for f in ['simulator/framework.py','calibration/gpu_adapter.py','calibration/communication_adapter.py','hbm_domain/att_port.py','hbm_domain/expert_port.py','die_model/simulate.py','hbm_domain/domain.hpp','final_integration/workload_adapter.py']]+[Path('expert_die_sim/placement.py'),Path('att_dram/integrated/final.py')]}
assert hashes['expert_die_sim/placement.py']==jf('e3_placement_validation')['source_sha']
assert sha(FINAL/'workload_adapter.py')==sha(S/'final_integration/workload_adapter.py')
assert jf('classification_identity_validation')['matched']==6144 and jf('e3_placement_validation')['experts']==1536
assert sum(int(x['calls']) for x in csvf('gpu_unsupported_shapes'))==267225
save('integration_input_manifest.json',dict(inputs=hashes,FINAL=str(FINAL),source=str(SRCGPU),original=str(G),reports=[p.read_text().splitlines()[0] for p in reports],profile=jf('classification_identity_validation'),e3=jf('e3_placement_validation'),routing=jf('router_trace_import_manifest'),calibration=jf('gpu_source_manifest')))
save('historical_source_protection.json',dict(head=(Q/'before/head').read_text().strip(),files={p.name:sha(p) for p in (Q/'before').iterdir()},excludes=['.venv','.git','__pycache__','SYS-EXP-00C','runtime_00c']))
save('initial_readiness_audit.json',dict(prior=jf('integration_readiness_final'),unresolved=csvf('missing_parameters_final'),scope='functional replay and isolated detailed diagnostics; unknown time symbolic'))
shutil.copyfile(I/'assumptions.yaml',Q/'assumptions.yaml')
shutil.copyfile(H/'communication_scenarios.yaml',Q/'communication_scenarios.yaml')
reg=jf('stack_resource_registry')
assert len(reg['banks'])==6144
for b in reg['banks']:
 assert b['base']==(b['stack_id']<<34)+(b['slice_id']<<28)+(b['bank_group_id']<<26)+(b['bank_id']<<24)
 b['domain']=b['stack_id'];b['clock_ps']=769
save('multi_stack_resource_registry.json',dict(banks=reg['banks'],authority='persistent native domain per stack; separate namespaces (stack,native uid)',clock='ps'))
save('hardware_resource_manifest.json',dict(topology=yaml.safe_load((FINAL/'static_placement_hardware_config.yaml').read_text()),resources={k:len({r[k] for r in reg['banks']}) for k in ['controller_id','command_bus_id','data_bus_id','tsv_group_id','bank_uid']},die_counts={'Normal':24,'ATT':12,'EXP':12},local_endpoint='slice-local, no external burst for internal supply',gpu_ports=1))
