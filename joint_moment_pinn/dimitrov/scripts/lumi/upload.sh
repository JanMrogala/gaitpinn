#!/bin/bash
# Upload the Dimitrov experiment to LUMI with rsync over 'ssh lumi.csc.fi'.  Run locally:
#   bash upload.sh            # scripts, dataset and configs
#   bash upload.sh configs    # any of: scripts data configs s4 all
# s4: dimitrov_data/s4/ (learning-curve child datasets, S4) -> WORK/data/s4/ with their relative symlinks kept as
#     links (no -L), so they resolve to WORK/data/dataset_final on LUMI; the stage4 configs go with 'configs'.
# scripts: camargo/scripts/*.py (trainers, run_config.py, physics-free evaluation helpers) and
#          dimitrov/scripts/*.py (splits_dim.py and the wrappers) into one WORK/scripts/ directory,
#          dimitrov/scripts/lumi/ into WORK/scripts/lumi/.  The trainers import splits only through the dataset's
#          meta.json and frames.npz, so the merged directory is enough.
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/dimitrov_pinn
ROOT=/path/to/pinn_feasibility
LOCAL_DATA=$ROOT/dimitrov_data/dataset_final
LOCAL_CAMARGO_SCRIPTS=$ROOT/camargo/scripts
LOCAL_SCRIPTS=$ROOT/dimitrov/scripts
LOCAL_CONFIGS=$ROOT/dimitrov_data/configs
LOCAL_S4=$ROOT/dimitrov_data/s4

RSYNC=(rsync -az --info=progress2 -e ssh --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude '__pycache__' --exclude '*.bak*')

up_scripts() {
    echo "== scripts: $LOCAL_CAMARGO_SCRIPTS/*.py + $LOCAL_SCRIPTS/*.py -> $REMOTE:$WORK/scripts/; lumi/ -> scripts/lumi/"
    "${RSYNC[@]}" "$LOCAL_CAMARGO_SCRIPTS"/*.py "$REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$LOCAL_SCRIPTS"/*.py "$REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$LOCAL_SCRIPTS/lumi/" "$REMOTE:$WORK/scripts/lumi/"
}
up_data() {
    if [ ! -f "$LOCAL_DATA/meta.json" ]; then
        echo "no $LOCAL_DATA/meta.json: run build_dim.py and finish_dim_dataset.py first" >&2
        exit 2
    fi
    echo "== dataset: $LOCAL_DATA/ -> $REMOTE:$WORK/data/dataset_final/"
    "${RSYNC[@]}" -L "$LOCAL_DATA/" "$REMOTE:$WORK/data/dataset_final/"
}
up_configs() {
    if [ ! -d "$LOCAL_CONFIGS" ]; then
        echo "no $LOCAL_CONFIGS: run make_configs_dim.py first" >&2
        exit 2
    fi
    echo "== configs: $LOCAL_CONFIGS/ -> $REMOTE:$WORK/configs/"
    "${RSYNC[@]}" "$LOCAL_CONFIGS/" "$REMOTE:$WORK/configs/"
}

up_s4() {
    if [ ! -d "$LOCAL_S4" ]; then
        echo "no $LOCAL_S4: run s4_subsets_dim.py first" >&2
        exit 2
    fi
    echo "== S4 datasets: $LOCAL_S4/ -> $REMOTE:$WORK/data/s4/ (symlinks kept)"
    "${RSYNC[@]}" "$LOCAL_S4/" "$REMOTE:$WORK/data/s4/"
}

if [ $# -eq 0 ]; then
    set -- all
fi
ssh "$REMOTE" "mkdir -p $WORK/configs $WORK/data/dataset_final $WORK/logs $WORK/results $WORK/scripts/lumi"
for part in "$@"; do
    case "$part" in
        all) up_scripts; up_data; up_configs ;;
        scripts) up_scripts ;;
        data) up_data ;;
        configs) up_configs ;;
        s4) up_s4; up_configs ;;
        *) echo "unknown part '$part' (scripts, data, configs, s4, all)" >&2; exit 2 ;;
    esac
done
echo "upload done ($*)"
