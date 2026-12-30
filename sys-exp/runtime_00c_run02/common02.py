from cutil import *
N,A1,OLD_TMP=[Path(os.environ[k]) for k in ('N','A1','OLD_TMP')]
def prev(name):return read(A1/(name+'.json'))
def table(name):return rows(A1/(name+'.csv'))
def data(name):return rows(Q/(name+'.csv'))
def area(n):
 return {r['scenario']:float(r['sram_cell_ratio'])*int(n)*8/(float(r['sram_occupancy'])*float(r['density_B_per_die_area'])) for r in rows(Z/'area_model_parameters.csv')}
def require(ok,label):
 if not ok:raise ValueError(label)
def init():
 prior='SYS-EXP-00C_report.md runtime_buffer_inventory.csv runtime_buffer_high_watermark.csv runtime_bank_capacity_validation.json communication_protocol_spec.md communication_runtime_tests.json exp_queue_credit_protocol.json exp_prefill_execution_tests.json att_context_switch_tests.json gpu_latency_lookup_table_final.csv gpu_latency_parameter_register.csv remaining_gpu_timing_gaps.csv full_system_execution_validation.json batch_execution_scope.csv functional_freeze_readiness.json timing_freeze_readiness.json'.split()
 evidence={name:sha(A1/name) for name in prior}
 assert all(prev(n)['status']=='PASS' for n in ['exp_prefill_execution_tests','att_context_switch_tests','communication_runtime_tests','full_system_execution_validation'])
 assert len(table('runtime_buffer_high_watermark'))==36*(384+48+3) and len(table('batch_execution_scope'))==60
 assert prev('runtime_bank_capacity_validation')['EXP_unfunded_B']==189184 and prev('exp_queue_credit_protocol')['config']['reference']==16
 assert all((prev(k)['decision']=='NO_GO') for k in ['functional_freeze_readiness','timing_freeze_readiness'])
 assert len(table('gpu_latency_parameter_register'))==1304 and sum(int(r['calls']) for r in table('remaining_gpu_timing_gaps'))==253016
 assert '16384' in (A1/'communication_protocol_spec.md').read_text() and '189,184' in (A1/'SYS-EXP-00C_report.md').read_text()
 assert any(r['domain']=='EXP' and r.get('unfunded_B')=='189184' for r in table('runtime_buffer_inventory'))
 for name in ['communication_scenarios.yaml','gpu_latency_lookup_table_final.csv']:shutil.copyfile(A1/name,Q/name)
 cfg=yaml.safe_load((A1/'assumptions.yaml').read_text());cfg['queue'].update(reference=1,sweep=[1],basis='one provisional credit shared by ECGs; no hardware depth inferred')
 cfg['wire'].update(endpoint_B=16384,basis='legacy B3 adapter ceiling only for original probes, no backing assumed',candidate_payload_B=dict(A1=32,A2_Q=2048,A2_K=32,A2_V=32,A3=512,E2_D=512,E2_E=256),physical_credit=None)
 cfg.update(fast=dict(exact='equality required, no dropped events',approximate_targets_percent=[5,10],approximate='not accepted by default'),physical='proposal only; no implicit allocation')
 save('assumptions.yaml',cfg)
 save('input_audit.json',dict(run01=evidence,parents=prev('experiment_manifest')['levels'],configuration=prev('historical_source_protection'),source={p.name:sha(p) for p in [Path('expert_die_sim/placement.py'),Path('expert_sim/computing_group.py'),Path('expert_sim/simulator.py'),Path('att_dram/integrated/final.py'),Path('att_dram/integrated/execution.py'),FINAL/'hot_cold_classification.csv',FINAL/'system_address_map.csv',FINAL/'kv_cache_mapping.csv',FINAL/'cold_expert_placement.csv']}))
if __name__=='__main__':init()
