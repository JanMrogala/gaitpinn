#!/bin/bash
# Fetch the follow-up experiments from LUMI (rsync over ssh).  Run locally:
#   bash fetch.sh lowdata     # WORK/results_lowdata/  -> exp_lowdata/runs/
#   bash fetch.sh physin      # WORK/results_physin/   -> exp_physinputs/runs/   (camargo/, dimitrov/)
#   bash fetch.sh transfer    # WORK/results_transfer/ -> exp_transfer/runs/     (C2D/, D2C/)
#   bash fetch.sh logs        # WORK/logs/             -> exp_common/lumi_logs/
#   bash fetch.sh all
# Everything fetched is untrusted data (parse with python3 -I, json.load, np.load(allow_pickle=False),
# torch.load(weights_only=True)).  ckpt.pt, *.tmp and lock files are not fetched.
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/exp_pinn
ROOT=/path/to/pinn_feasibility
RSYNC=(rsync -az --info=progress2 -e "ssh -o BatchMode=yes -o ConnectTimeout=40" --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude 'ckpt.pt' --exclude '.krr*.lock' --exclude '.run.lock')
if [ $# -eq 0 ]; then set -- all; fi
for part in "$@"; do
    case "$part" in
        lowdata|all)  mkdir -p "$ROOT/exp_lowdata/runs";    echo "== results_lowdata -> exp_lowdata/runs/";    "${RSYNC[@]}" "$REMOTE:$WORK/results_lowdata/"  "$ROOT/exp_lowdata/runs/" ;;&
        physin|all)   mkdir -p "$ROOT/exp_physinputs/runs"; echo "== results_physin -> exp_physinputs/runs/";  "${RSYNC[@]}" "$REMOTE:$WORK/results_physin/"   "$ROOT/exp_physinputs/runs/" ;;&
        transfer|all) mkdir -p "$ROOT/exp_transfer/runs";   echo "== results_transfer -> exp_transfer/runs/";  "${RSYNC[@]}" "$REMOTE:$WORK/results_transfer/" "$ROOT/exp_transfer/runs/" ;;&
        logs|all)     mkdir -p "$ROOT/exp_common/lumi_logs"; echo "== logs -> exp_common/lumi_logs/";          "${RSYNC[@]}" "$REMOTE:$WORK/logs/"             "$ROOT/exp_common/lumi_logs/" ;;&
        lowdata|physin|transfer|logs|all) ;;
        *) echo "unknown part '$part' (lowdata, physin, transfer, logs, all)" >&2; exit 2 ;;
    esac
done
echo "fetch done ($*)"
