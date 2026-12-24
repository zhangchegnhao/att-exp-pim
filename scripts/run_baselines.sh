#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results
( cd third_party/LLMSimulator/build && ./run ../config.yaml ) > logs/llm_default.log 2>&1
repo=third_party/attacc_simulator
.venv/bin/python "$repo/ramulator2/trace_gen/gen_trace_attacc_bank.py" --dhead 128 --nhead 1 --seqlen 128 --dbyte 2 --output "$repo/ramulator2/trace_gen/attacc_bank.trace" > logs/attacc_trace.log 2>&1
( cd "$repo/ramulator2" && ./ramulator2 -f attacc_bank.yaml ) > logs/attacc_bank_ramulator.log 2>&1
( cd "$repo" && PATH="../../.venv/bin:$PATH" PYTHONPATH=../../.venv/lib/python3.10/site-packages:.. ../../.venv/bin/python main.py --system dgx-attacc --gpu A100a --ngpu 8 --model GPT-175B --lin 128 --lout 2 --batch 1 --pim bank ) > logs/attacc_bank_system.log 2>&1
