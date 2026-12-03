#!/bin/bash
# chain_stage1.sh: remaining stage-1 waves 4,5,6 / 7,8,9 / 10, each submitted only if the latest projection passed for it;
# stops on any FAIL.  Operational helper.
set -uo pipefail
EXP=/path/to/pinn_feasibility/exp_revision/matched; cd $EXP
WAVES=("4,5,6" "7,8,9" "10")
NEXTW=("7,8,9" "10" "")
for i in 0 1 2; do
  W=${WAVES[$i]}
  P=$(ls -t results/eval_files/projection_*.json | head -1)
  ok=$(python3 -I -c "import json,sys;d=json.load(open('$P'));print(int(bool(d.get('pass')) and d.get('tier_used')=='T0' and not d.get('stop')))")
  pw=$(python3 -I -c "import json;d=json.load(open('$P'));print(','.join(str(x) for x in (d.get('largest_passing_wave') or [])))")
  if [ "$ok" != 1 ] || [ "$pw" != "$W" ]; then echo "STOP: projection $P pass=$ok wave=$pw expected $W"; exit 1; fi
  echo "== $(date -u +%H:%M) submit stage1 wave $W"
  first=$(bash ops/submit_wave.sh stage1 $W | tail -1 | awk '{print $1}') || { echo "STOP: submit failed"; exit 1; }
  [ -n "$first" ] || { echo "STOP: no job id"; exit 1; }
  bash ops/wait_queue.sh $first | tail -20
  if [ -n "${NEXTW[$i]}" ]; then bash ops/after_wave.sh stage1 stage1 ${NEXTW[$i]}; else bash ops/after_wave.sh stage1 stage2 0; fi
  grep -E '\|(FAILED|TIMEOUT|CANCELLED|OUT_OF_MEMORY|NODE_FAIL)' results/eval_files/sacct_latest.txt && { echo "STOP: failed task"; exit 1; }
  grep -q 'FAIL' results/eval_files/gates_stamps_stage1.txt && { echo "STOP: stamp FAIL"; exit 1; }
done
echo "stage 1 complete"
