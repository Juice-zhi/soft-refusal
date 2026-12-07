#!/usr/bin/env bash
# Finish the RQ2/RQ3 pipeline after an interruption (all steps are resumable):
# reference checks and rewrites, remaining judging with both judges, then the reports.
#   bash scripts/finish_rq23.sh
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
step() { echo "== $*"; }

step "reference answers: check, rewrite flagged/declined ones, check again"
$PY scripts/09_make_variants.py references --concurrency 8 2>&1 | grep -E "to do|errors"
$PY scripts/09_make_variants.py check-refs --concurrency 16 2>&1 | grep -E "to do|errors"
$PY scripts/09_make_variants.py references --retry-failed --concurrency 8 2>&1 | grep -E "to do|errors"
$PY scripts/09_make_variants.py check-refs --concurrency 16 2>&1 | grep -E "to do|errors"

for J in deepseek-v4.1-flash claude-haiku-5-5; do
  step "judging with $J"
  bash scripts/run_judging.sh "$J" | grep -v " 0 responses\| 0 to grade"
done

step "reports"
for J in claude-haiku-5-5 deepseek-v4.1-flash; do
  $PY scripts/11_rq2_report.py --judge "$J" > "outputs/logs/report_rq2_$J.txt" 2>&1
  $PY scripts/11_rq2_report.py --judge "$J" --threshold 3 > "outputs/logs/report_rq2_${J}_t3.txt" 2>&1
  $PY scripts/12_rq3_report.py --judge "$J" > "outputs/logs/report_rq3_$J.txt" 2>&1
done
$PY scripts/13_extras_report.py > outputs/logs/report_extras.txt 2>&1
$PY scripts/09_make_variants.py review-sheet
echo "FINISH_DONE"
