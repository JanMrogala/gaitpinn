#!/bin/bash
# Fetch the Dimitrov experiment from LUMI with rsync over 'ssh lumi.csc.fi'.  Run locally:
#   bash fetch.sh             # WORK/results/ -> dimitrov_data/lumi_results/
#   bash fetch.sh logs        # any of: results logs s4 all   (s4: WORK/results_s4/ -> dimitrov_data/lumi_results_s4/)
# Everything fetched is untrusted data (parse with python3 -I, json.load, np.load(allow_pickle=False),
# torch.load(weights_only=True)).  Resume checkpoints (ckpt.pt), temporary files (*.tmp, *.tmp<pid>) and lock
# files (.krr_<job>.lock, <run>/.run.lock) are not fetched.
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/dimitrov_pinn
ROOT=/path/to/pinn_feasibility
LOCAL_RESULTS=$ROOT/dimitrov_data/lumi_results
LOCAL_LOGS=$ROOT/dimitrov_data/lumi_logs
LOCAL_S4=$ROOT/dimitrov_data/lumi_results_s4

RSYNC=(rsync -az --info=progress2 -e ssh --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude 'ckpt.pt'
       --exclude '.krr*.lock' --exclude '.run.lock')

if [ $# -eq 0 ]; then
    set -- results
fi
for part in "$@"; do
    case "$part" in
        results|all)
            mkdir -p "$LOCAL_RESULTS"
            echo "== $REMOTE:$WORK/results/ -> $LOCAL_RESULTS/"
            "${RSYNC[@]}" "$REMOTE:$WORK/results/" "$LOCAL_RESULTS/" ;;&
        logs|all)
            mkdir -p "$LOCAL_LOGS"
            echo "== $REMOTE:$WORK/logs/ -> $LOCAL_LOGS/"
            "${RSYNC[@]}" "$REMOTE:$WORK/logs/" "$LOCAL_LOGS/" ;;&
        s4|all)
            mkdir -p "$LOCAL_S4"
            echo "== $REMOTE:$WORK/results_s4/ -> $LOCAL_S4/"
            "${RSYNC[@]}" "$REMOTE:$WORK/results_s4/" "$LOCAL_S4/" ;;&
        results|logs|s4|all) ;;
        *) echo "unknown part '$part' (results, logs, s4, all)" >&2; exit 2 ;;
    esac
done
echo "fetch done ($*)"
