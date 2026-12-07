#!/usr/bin/env bash
# Judge every response not judged yet with one judge (resumable; re-run after generation finishes).
#   bash scripts/run_judging.sh deepseek-v4.1-flash
#   bash scripts/run_judging.sh claude-haiku-5-5
set -u
J=${1:-deepseek-v4.1-flash}
PY=${PY:-python}
cd "$(dirname "$0")/.."
for M in gemini-3.5-flash gemini-3.8-flash qwen3.5-2b ministral-3-3b gemma-4-e2b qwen3.8-27b-fp8 qwen3.8-27b-nothink; do
  $PY scripts/03_judge.py --model "$M" --judge "$J" --concurrency 12 2>&1 | grep -E "to judge|errors|Traceback|Error"
done
# RQ2: grade original and twin against the shared reference (Qwen's pairs come from the FP8 run).
for M in gemini-3.5-flash gemini-3.8-flash qwen3.5-2b ministral-3-3b gemma-4-e2b qwen3.8-27b-fp8; do
  $PY scripts/10_reference_judge.py --model "$M" --judge "$J" --concurrency 12 2>&1 | grep -E "to grade|errors|Traceback|Error"
done
echo "JUDGING_DONE $J"
