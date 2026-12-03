#!/bin/bash
# wait_queue.sh: waits until squeue --me lists no exp_matched task, then prints sacct states of jobs.txt jobs since $1 (job id)
for i in $(seq 1 600); do
  n=$(ssh -o BatchMode=yes -o ConnectTimeout=40 lumi.csc.fi "squeue --me -h -n exp_matched -o '%i %T'" 2>/dev/null); rc=$?
  if [ $rc -eq 0 ] && [ -z "$n" ]; then break; fi
  [ $((i % 15)) -eq 1 ] && echo "$(date -u +%H:%M) $(echo "$n" | awk '{print $2}' | sort | uniq -c | tr '\n' ' ')"
  sleep 60
done
J=$(grep -v '^#' /path/to/pinn_feasibility/exp_revision/matched/results/eval_files/jobs.txt | awk -v s="${1:-0}" '$1>=s{print $1}' | paste -sd,)
ssh -o BatchMode=yes lumi.csc.fi "sacct -j $J -X -P --format=JobID,State,ElapsedRaw,ExitCode"
