#!/bin/bash
# Upload to LUMI with rsync over 'ssh lumi.csc.fi'.  Run locally:
#   bash upload.sh            # scripts, dataset and configs
#   bash upload.sh configs    # any of: scripts data configs all
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/camargo_pinn
LOCAL_DATA=/path/to/pinn_feasibility/camargo_data/dataset_v1
LOCAL_SCRIPTS=/path/to/pinn_feasibility/camargo/scripts
LOCAL_CONFIGS=/path/to/pinn_feasibility/camargo_data/configs
LOCAL_RESULTS=/path/to/pinn_feasibility/camargo_data/lumi_results

RSYNC=(rsync -az --info=progress2 -e ssh --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude '__pycache__')

up_scripts() {
    echo "== scripts: $LOCAL_SCRIPTS/*.py and lumi/ -> $REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$LOCAL_SCRIPTS"/*.py "$REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$LOCAL_SCRIPTS/lumi/" "$REMOTE:$WORK/scripts/lumi/"
}
up_data() {
    if [ ! -f "$LOCAL_DATA/meta.json" ]; then
        echo "no $LOCAL_DATA/meta.json: build the dataset first" >&2
        exit 2
    fi
    echo "== dataset: $LOCAL_DATA/ -> $REMOTE:$WORK/data/dataset_v1/"
    "${RSYNC[@]}" "$LOCAL_DATA/" "$REMOTE:$WORK/data/dataset_v1/"
}
up_configs() {
    if [ ! -d "$LOCAL_CONFIGS" ]; then
        echo "no $LOCAL_CONFIGS: run make_configs.py first" >&2
        exit 2
    fi
    echo "== configs: $LOCAL_CONFIGS/ -> $REMOTE:$WORK/configs/"
    "${RSYNC[@]}" "$LOCAL_CONFIGS/" "$REMOTE:$WORK/configs/"
}

if [ $# -eq 0 ]; then
    set -- all
fi
ssh "$REMOTE" "mkdir -p $WORK/configs $WORK/data/dataset_v1 $WORK/logs $WORK/results $WORK/pilot_results $WORK/scripts/lumi"
for part in "$@"; do
    case "$part" in
        all) up_scripts; up_data; up_configs ;;
        scripts) up_scripts ;;
        data) up_data ;;
        configs) up_configs ;;
        *) echo "unknown part '$part' (scripts, data, configs, all)" >&2; exit 2 ;;
    esac
done
echo "upload done ($*)"
