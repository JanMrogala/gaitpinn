#!/bin/bash
# Fetch run outputs of the matched physics-layer experiment from LUMI (exp_revision/matched/PRE_SPEC.md 10 "Data",
# 13 steps 3-4, 16.13; implementation m8).  Modelled on exp_pde_pinn/scripts/lumi/fetch_pde.sh (same REMOTE, ssh
# options and excludes).  Run locally:
#   bash fetch_matched.sh STAGE [--selection results/eval_files/selection.json] [--with-test]
#       STAGE = k1a | stage1 | stage2 | asp | div
#       WORK/results_matched/<STAGE>/ -> exp_revision/matched/runs/<STAGE>/   (never ckpt.pt, *.tmp, lock files)
#       log.txt of every run -> runs/logs/<STAGE>/<run>/log.txt (not into the run dir)
#       wrench_*.npy: stage2 all runs (B and GB write them); stage1 only the selected seed-0 B and GB runs named by
#         --selection (without --selection no stage-1 wrench file is fetched); k1a, asp, div none
#       Blind by default: pred_test*, wrench_test* and test_metrics.json are NOT fetched (selection, projection and
#         the K-rules need none; idx_*.npy are row indices and are fetched for C9(e)).  --with-test fetches them too:
#         only after the last planned run of the experiment has finished, for C7, C9(e-f) and the one --final run
#         (13 steps 4-6); nothing fetched is read before the gates that are allowed to read it.
#   bash fetch_matched.sh logs      # WORK/logs/exp_matched_* -> runs/logs/slurm/
# FETCH_DRY_RUN=1 prints the rsync commands (and the stage-1 wrench filter) instead of running them.
# After a fetch the stamp checks (tests/check_stamps.py) are run on runs/<STAGE>; exit 1 if they fail.
# Fetched files are untrusted data: parse them with python3 -I, json.load, np.load(allow_pickle=False),
# torch.load(weights_only=True); nothing fetched is executed.
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/exp_matched
ROOT=/path/to/pinn_feasibility
EXP=$ROOT/exp_revision/matched
PY=${PYTHON:-python3}
RSYNC=(rsync -az --info=progress2 -e "ssh -o BatchMode=yes -o ConnectTimeout=40" --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude 'ckpt.pt' --exclude '.run.lock' --exclude '.krr*.lock' --exclude '.*.tmp')
NOTEST=(--exclude 'pred_test*' --exclude 'wrench_test*' --exclude 'test_metrics.json')
if [ "${FETCH_DRY_RUN:-0}" = 1 ]; then RSYNC=(echo "${RSYNC[@]}"); fi

usage() { echo "usage: fetch_matched.sh k1a|stage1|stage2|asp|div [--selection FILE] [--with-test] | logs" >&2; exit 2; }
[ $# -ge 1 ] || usage
STAGE=$1; shift
SELECTION=""
WITH_TEST=0
while [ $# -gt 0 ]; do
    case "$1" in
        --selection) [ $# -ge 2 ] || usage; SELECTION=$2; shift 2 ;;
        --with-test) WITH_TEST=1; shift ;;
        *) usage ;;
    esac
done

if [ "$STAGE" = logs ]; then
    mkdir -p "$EXP/runs/logs/slurm"
    echo "== logs/exp_matched_* -> runs/logs/slurm/"
    "${RSYNC[@]}" --include 'exp_matched_*' --exclude '*' "$REMOTE:$WORK/logs/" "$EXP/runs/logs/slurm/"
    exit 0
fi
case "$STAGE" in k1a|stage1|stage2|asp|div) ;; *) usage ;; esac
BLIND=()
if [ $WITH_TEST -eq 0 ]; then BLIND=("${NOTEST[@]}"); fi
SRC="$REMOTE:$WORK/results_matched/$STAGE/"
DST="$EXP/runs/$STAGE/"
if [ "${FETCH_DRY_RUN:-0}" != 1 ]; then mkdir -p "$DST" "$EXP/runs/logs/$STAGE"; fi

echo "== results_matched/$STAGE -> runs/$STAGE/ ($([ $WITH_TEST -eq 1 ] && echo 'with test files' || echo 'no test files'); no ckpt.pt, no log.txt, no wrench files)"
"${RSYNC[@]}" "${BLIND[@]}" --exclude 'log.txt' --exclude 'wrench_*' "$SRC" "$DST"

echo "== log.txt -> runs/logs/$STAGE/<run>/log.txt"
"${RSYNC[@]}" --include '*/' --include 'log.txt' --exclude '*' --prune-empty-dirs "$SRC" "$EXP/runs/logs/$STAGE/"

case "$STAGE" in
    stage2)
        echo "== wrench_*.npy of every stage-2 run"
        "${RSYNC[@]}" "${BLIND[@]}" --include '*/' --include 'wrench_*.npy' --exclude '*' --prune-empty-dirs "$SRC" "$DST" ;;
    stage1)
        if [ -z "$SELECTION" ]; then
            echo "== no --selection: no stage-1 wrench file fetched"
        else
            if [ ! -f "$SELECTION" ]; then echo "missing $SELECTION" >&2; exit 2; fi
            FILTER=$(mktemp)
            trap 'rm -f "$FILTER"' EXIT
            # the selected seed-0 runs of B and GB (status usable) from selection.json; parsed as data only
            "$PY" -I -B -c '
import json, re, sys
sel = json.load(open(sys.argv[1]))
pat = re.compile(r"^[A-Za-z0-9_.-]+$")
for f, arms in sorted(sel["folds"].items()):
    for arm in ("B", "GB"):
        e = arms.get(arm) or {}
        if e.get("status") == "usable" and e.get("config_id"):
            name = "f%02d_%s_%s_s0" % (int(f), arm, e["config_id"])
            if not pat.match(name):
                raise SystemExit("bad run name %r" % name)
            print(name)
' "$SELECTION" > "$FILTER.names"
            {
                if [ $WITH_TEST -eq 0 ]; then echo "- wrench_test*"; fi
                while read -r n; do echo "+ /$n/"; echo "+ /$n/wrench_*.npy"; done < "$FILTER.names"
                echo "- *"
            } > "$FILTER"
            echo "== wrench_*.npy of the $(wc -l < "$FILTER.names") selected seed-0 B and GB runs"
            if [ "${FETCH_DRY_RUN:-0}" = 1 ]; then cat "$FILTER"; fi
            "${RSYNC[@]}" --filter="merge $FILTER" "$SRC" "$DST"
            rm -f "$FILTER.names"
        fi ;;
    *) ;;
esac
echo "fetch done ($STAGE)"
# the post-fetch stamp checks (12 "Gate order", C8, 13 step 4): config.json build stamps vs code freeze 1, the uploaded
# cfg values, the cadence and gemm; recorded with 'bash scripts/run_gates.sh stamps STAGE' before the runs are used
if [ "${FETCH_DRY_RUN:-0}" != 1 ]; then
    echo "== stamp checks of runs/$STAGE (record them with: bash scripts/run_gates.sh stamps $STAGE)"
    rc=0
    OUTTXT=$("$PY" -I -B "$EXP/scripts/tests/check_stamps.py" --stages "$STAGE") || rc=$?
    echo "$OUTTXT" | tail -n 25
    if [ $rc -ne 0 ]; then
        echo "STAMP CHECKS FAIL for runs/$STAGE: do not use these runs before the cause is found" >&2
        exit 1
    fi
fi
