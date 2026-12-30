source "$(dirname "$0")/env.sh"
mkdir -p "$B/b0/logs" "$TMPD/b0"
source "$X/env.sh" "$B/b0" "$TMPD/b0"
bash "$X/original.sh" "$D" "$T"
bash "$X/capture.sh" "$D" "$T"
bash "$X/build.sh" "$D" "$T" ddr
python "$X/native.py"
bash "$X/build.sh" "$D" "$T" hbm
for step in contracts diagnostics attention;do python "$X/$step.py";done
bash "$X/exp_probe.sh" "$D" "$T"
for step in experts persist prototype;do python "$X/$step.py";done
bash "$X/regress.sh" "$D" "$T"
for step in validate evidence;do python "$X/$step.py";done
for f in attention_supply_tests.csv expert_supply_tests.csv backpressure_validation.json data_supply_trace.jsonl cosimulation_event_trace.jsonl ramulator2_request_trace.jsonl ramulator2_smoke_results.csv hbm_requests.csv logs/k4_reference.json orig/output.csv orig/attacc_bank.trace orig/ramulator.out logs/llm.log regression_results.json clock_conversion_tests.json persistent_state_tests.json integration_readiness.json exp_events/verified.json;do cmp "$OLD/$f" "$D/$f";echo "MATCH $f";done
