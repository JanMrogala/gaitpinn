#!/bin/bash
# after_wave.sh STAGE NEXT_STAGE NEXT_WAVE: fetch STAGE (blind), record stamp gate, sacct ledger of all jobs.txt jobs,
# projection + 11.4 check for the proposed next wave.  Operational helper (not frozen code).
set -uo pipefail
EXP=/path/to/pinn_feasibility/exp_revision/matched; cd $EXP
STAGE=$1; NEXT=$2; WAVE=$3
S=/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/cbb0df9d-84f3-424e-b103-9579183d637e/scratchpad
bash scripts/lumi/fetch_matched.sh $STAGE > $S/fetch_$STAGE.log 2>&1; echo "fetch exit $?"
grep -E '^(PASS|FAIL)' $S/fetch_$STAGE.log | tail -4
bash scripts/run_gates.sh stamps $STAGE --overwrite 2>&1 | tail -1
J=$(grep -v '^#' results/eval_files/jobs.txt | awk '{print $1}' | paste -sd,)
ssh -o BatchMode=yes lumi.csc.fi "echo '# UTC '\$(date -u +%Y-%m-%dT%H:%M:%SZ); sacct -j $J -X -P --format=JobID,JobName,State,Timelimit,ElapsedRaw,ReqTRES,AllocTRES" > results/eval_files/sacct_latest.txt
grep -v '^#' results/eval_files/sacct_latest.txt | awk -F'|' 'NR>1{print $3}' | sort | uniq -c
python3 -I -B scripts/ledger_matched.py results/eval_files/sacct_latest.txt --jobs results/eval_files/jobs.txt --out results/eval_files/ledger.json --overwrite 2>&1 | tail -2
python3 -I -B scripts/project_matched.py --ledger results/eval_files/ledger.json --runs runs --next $NEXT --wave $WAVE 2>&1 | tail -6
