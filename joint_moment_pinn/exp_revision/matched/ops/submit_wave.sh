#!/bin/bash
# submit_wave.sh STAGE FOLDS (e.g. stage1 1,2,3): submits exactly the configs_matched/STAGE/submit.txt lines of those
# folds from WORK, only if squeue --me lists no exp_matched task; appends job ids to results/eval_files/jobs.txt with the
# '# stage=<stage> fold=<ff> <comment> submitted <UTC>' convention (PRE_SPEC 11.4, implementation note 9).
# Operational helper (not part of the frozen code); run only after project_matched.py passed for this wave.
# v2 (2026-11-09): STAGE may be a comma list (e.g. asp,div): all lines go in ONE remote call, so the empty-queue guard
# no longer blocks the second stage of a combined wave; ALLOW_JOBS=<id,id> (env) excludes already-submitted jobs of the
# same wave from the guard.
set -euo pipefail
EXP=/path/to/pinn_feasibility/exp_revision/matched
STAGES=$1; FOLDS=$2
lines=(); comments=(); folds=(); stl=()
IFS=, read -ra FL <<< "$FOLDS"
IFS=, read -ra SL <<< "$STAGES"
for STAGE in "${SL[@]}"; do
 SUB=$EXP/configs_matched/$STAGE/submit.txt
 for f in "${FL[@]}"; do
  ff=$(printf '%02d' "$f")
  while IFS= read -r l; do
    lines+=("${l%%   #*}"); comments+=("$(echo "$l" | sed -E 's/.*# [a-z0-9]+ fold [0-9]+: //')"); folds+=("$ff"); stl+=("$STAGE")
  done < <(grep -E "^sbatch .*# $STAGE fold $ff:" "$SUB")
 done
done
[ ${#lines[@]} -gt 0 ] || { echo "no submit lines for $STAGES folds $FOLDS" >&2; exit 2; }
ALLOW=${ALLOW_JOBS:-NONE}; ALLOW_RE=$(echo "$ALLOW" | sed 's/,/|/g')
printf '%s\n' "${lines[@]}" > /tmp/submit_wave_$$.txt
REMOTE_SCRIPT="cd /scratch/PROJECT_ID/USERNAME/exp_matched || exit 2; n=\$(squeue --me -h -o '%A %j' | grep exp_matched | grep -Evc '^($ALLOW_RE) ' || true); if [ \"\$n\" != 0 ]; then echo QUEUE_NOT_EMPTY \$n; exit 3; fi
$(printf '%s\n' "${lines[@]}")"
OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=40 lumi.csc.fi "$REMOTE_SCRIPT" 2>&1) || { echo "$OUT"; exit 3; }
echo "$OUT"
U=$(date -u +%Y-%m-%dT%H:%M:%SZ)
mapfile -t J < <(echo "$OUT" | grep -o 'Submitted batch job [0-9]*' | awk '{print $4}')
[ ${#J[@]} -eq ${#lines[@]} ] || echo "WARNING: ${#J[@]} job ids for ${#lines[@]} lines" >&2
for i in "${!J[@]}"; do echo "${J[$i]}  # stage=${stl[$i]} fold=${folds[$i]} ${comments[$i]} submitted $U" >> $EXP/results/eval_files/jobs.txt; done
rm -f /tmp/submit_wave_$$.txt
echo "${J[*]}"
