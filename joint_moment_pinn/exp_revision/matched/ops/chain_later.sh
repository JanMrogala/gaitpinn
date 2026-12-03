#!/bin/bash
# chain_later.sh: stage-2 waves fold 0..10, then asp+div waves fold 0..10 (one fold per wave; PRE_SPEC 11.4, impl note 9).
# Before each wave: project_matched.py for exactly that wave must PASS at T0 with stop false; else STOP.
# After each wave: fetch (blind), stamp gates, ledger; STOP on any failed task or stamp FAIL.  Operational helper.
set -uo pipefail
EXP=/path/to/pinn_feasibility/exp_revision/matched; cd $EXP
S=/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/cbb0df9d-84f3-424e-b103-9579183d637e/scratchpad
WAVES=(); for f in $(seq 0 10); do WAVES+=("stage2:$f"); done; for f in $(seq 0 10); do WAVES+=("asp,div:$f"); done
START=${1:-0}
ledger() {
  J=$(grep -v '^#' results/eval_files/jobs.txt | awk '{print $1}' | paste -sd,)
  ssh -o BatchMode=yes lumi.csc.fi "echo '# UTC '\$(date -u +%Y-%m-%dT%H:%M:%SZ); sacct -j $J -X -P --format=JobID,JobName,State,Timelimit,ElapsedRaw,ReqTRES,AllocTRES" > results/eval_files/sacct_latest.txt
  python3 -I -B scripts/ledger_matched.py results/eval_files/sacct_latest.txt --jobs results/eval_files/jobs.txt --out results/eval_files/ledger.json --overwrite 2>&1 | tail -2
}
for ((i=START; i<${#WAVES[@]}; i++)); do
  ST=${WAVES[$i]%%:*}; F=${WAVES[$i]##*:}
  ledger
  out=$(python3 -I -B scripts/project_matched.py --ledger results/eval_files/ledger.json --runs runs --next $ST --wave $F 2>&1); echo "$out" | tail -3
  P=$(ls -t results/eval_files/projection_*.json | head -1)
  ok=$(python3 -I -c "import json;d=json.load(open('$P'));print(int(bool(d.get('pass')) and d.get('tier_used')=='T0' and not d.get('stop') and [int(x) for x in (d.get('largest_passing_wave') or [])]==[$F]))")
  [ "$ok" = 1 ] || { echo "STOP at wave $i ($ST fold $F): projection $P"; exit 1; }
  echo "== $(date -u +%H:%M) wave $i: submit $ST fold $F"
  # v2: one submit call per wave; on the restart wave, SUBMIT_STAGES/ALLOW_JOBS (env) cover stages already submitted
  sub=$ST; allow=""
  if [ $i -eq $START ] && [ -n "${SUBMIT_STAGES:-}" ]; then sub=$SUBMIT_STAGES; allow=${ALLOW_JOBS:-}; fi
  ids=$(ALLOW_JOBS=$allow bash ops/submit_wave.sh $sub $F | tail -1) || { echo "STOP: submit $sub failed"; exit 1; }
  first=$(echo $ids ${allow//,/ } | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -n | head -1)
  [ -n "$first" ] || { echo "STOP: no job id"; exit 1; }
  bash ops/wait_queue.sh $first > $S/wait_$i.log 2>&1
  grep -E '\|(FAILED|TIMEOUT|CANCELLED|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED)' $S/wait_$i.log && { echo "STOP: failed task in wave $i"; cat $S/wait_$i.log | tail -20; exit 1; }
  for st in ${ST//,/ }; do
    bash scripts/lumi/fetch_matched.sh $st > $S/fetch_${st}_$i.log 2>&1 || { echo "STOP: fetch/stamps $st failed (see $S/fetch_${st}_$i.log)"; tail -5 $S/fetch_${st}_$i.log; exit 1; }
    bash scripts/run_gates.sh stamps $st --overwrite 2>&1 | tail -1
    grep -q 'overall PASS' results/eval_files/gates_stamps_$st.txt || { echo "STOP: stamp FAIL $st"; exit 1; }
  done
done
ledger
echo "all later waves complete"
