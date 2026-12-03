#!/bin/bash
# Fetch from LUMI with rsync over 'ssh lumi.csc.fi'.  Run locally:
#   bash fetch.sh             # WORK/results/ -> LOCAL_RESULTS/
#   bash fetch.sh pilot logs  # any of: results pilot logs all
# pilot -> LOCAL_RESULTS/../lumi_pilot_results/, logs -> LOCAL_RESULTS/../lumi_logs/.
# Resume checkpoints (ckpt.pt) of unfinished runs, temporary files (*.tmp, and *.tmp<pid> as train.py
# and bench_tcn.py name them, e.g. ckpt.pt.tmp12345) and the lock files (.krr_<job>.lock,
# results/<run>/.run.lock) are not fetched.
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/camargo_pinn
LOCAL_DATA=/path/to/pinn_feasibility/camargo_data/dataset_v1
LOCAL_SCRIPTS=/path/to/pinn_feasibility/camargo/scripts
LOCAL_CONFIGS=/path/to/pinn_feasibility/camargo_data/configs
LOCAL_RESULTS=/path/to/pinn_feasibility/camargo_data/lumi_results

RSYNC=(rsync -az --info=progress2 -e ssh --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude 'ckpt.pt'
       --exclude '.krr*.lock' --exclude '.run.lock')
PARENT=$(dirname "$LOCAL_RESULTS")

if [ $# -eq 0 ]; then
    set -- results
fi
for part in "$@"; do
    case "$part" in
        results|all)
            mkdir -p "$LOCAL_RESULTS"
            echo "== $REMOTE:$WORK/results/ -> $LOCAL_RESULTS/"
            "${RSYNC[@]}" "$REMOTE:$WORK/results/" "$LOCAL_RESULTS/" ;;&
        pilot|all)
            mkdir -p "$PARENT/lumi_pilot_results"
            echo "== $REMOTE:$WORK/pilot_results/ -> $PARENT/lumi_pilot_results/"
            "${RSYNC[@]}" "$REMOTE:$WORK/pilot_results/" "$PARENT/lumi_pilot_results/" ;;&
        logs|all)
            mkdir -p "$PARENT/lumi_logs"
            echo "== $REMOTE:$WORK/logs/ -> $PARENT/lumi_logs/"
            "${RSYNC[@]}" "$REMOTE:$WORK/logs/" "$PARENT/lumi_logs/" ;;&
        results|pilot|logs|all) ;;
        *) echo "unknown part '$part' (results, pilot, logs, all)" >&2; exit 2 ;;
    esac
done
echo "fetch done ($*)"
