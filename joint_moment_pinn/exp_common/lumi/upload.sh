#!/bin/bash
# Upload the follow-up experiments (exp_lowdata, exp_physinputs, exp_transfer) to the LUMI work dir
# /scratch/PROJECT_ID/USERNAME/exp_pinn with rsync over 'ssh lumi.csc.fi'.  Run locally:
#   bash upload.sh layout     # create the work dir and its symlinks to the Camargo/Dimitrov data and results
#   bash upload.sh scripts    # camargo/scripts/*.py + dimitrov/scripts/*.py + exp_*/scripts/*.py + exp_common/*.py
#                             # -> WORK/scripts/; exp_common/lumi/*.sbatch -> WORK/scripts/lumi/
#   bash upload.sh configs    # configs_lowdata/, configs_physin/, configs_transfer/
#   bash upload.sh s4         # camargo_data/s4/ -> WORK/data/s4/ (symlinks kept; normally the children are
#                             # built on LUMI with make_subsets_cam.py instead and compared by --digest)
#   bash upload.sh all        # layout scripts configs
# Layout on LUMI (symlinks, nothing copied):
#   data/dataset_a7    -> ../../camargo_pinn/data/dataset_a7      data/dataset_v1 -> ../../camargo_pinn/data/dataset_v1
#   data/dataset_final -> ../../dimitrov_pinn/data/dataset_final
#   sources/camargo_a7 -> ../../camargo_pinn/results_a7            sources/dimitrov -> ../../dimitrov_pinn/results
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/exp_pinn
ROOT=/path/to/pinn_feasibility
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=40)
RSYNC=(rsync -az --info=progress2 -e "ssh -o BatchMode=yes -o ConnectTimeout=40" --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude '__pycache__' --exclude '*.bak*')

up_layout() {
    echo "== layout: $REMOTE:$WORK (directories and symlinks)"
    "${SSH[@]}" "$REMOTE" "set -e; mkdir -p $WORK/scripts/lumi $WORK/data $WORK/sources $WORK/logs $WORK/results_lowdata $WORK/results_physin/camargo $WORK/results_physin/dimitrov $WORK/results_transfer $WORK/configs_lowdata $WORK/configs_physin $WORK/configs_transfer;
        cd $WORK/data; ln -sfn ../../camargo_pinn/data/dataset_a7 dataset_a7; ln -sfn ../../camargo_pinn/data/dataset_v1 dataset_v1; ln -sfn ../../dimitrov_pinn/data/dataset_final dataset_final;
        cd $WORK/sources; ln -sfn ../../camargo_pinn/results_a7 camargo_a7; ln -sfn ../../dimitrov_pinn/results dimitrov;
        cd $WORK; ls -la data sources; test -f data/dataset_a7/meta.json && test -f data/dataset_final/meta.json && test -f data/dataset_a7/Y.npy && echo 'layout ok'"
}
up_scripts() {
    echo "== scripts -> $REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$ROOT"/camargo/scripts/*.py "$REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$ROOT"/dimitrov/scripts/*.py "$REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$ROOT"/exp_common/*.py "$ROOT"/exp_lowdata/scripts/*.py "$ROOT"/exp_physinputs/scripts/*.py "$ROOT"/exp_transfer/scripts/*.py "$REMOTE:$WORK/scripts/"
    "${RSYNC[@]}" "$ROOT"/exp_common/lumi/*.sbatch "$REMOTE:$WORK/scripts/lumi/"
}
up_configs() {
    for c in configs_lowdata configs_physin configs_transfer; do
        if [ -d "$ROOT/camargo_data/$c" ]; then
            echo "== $c -> $REMOTE:$WORK/$c/"
            "${RSYNC[@]}" "$ROOT/camargo_data/$c/" "$REMOTE:$WORK/$c/"
        else
            echo "   (no $ROOT/camargo_data/$c)"
        fi
    done
}
up_s4() {
    echo "== camargo_data/s4/ -> $REMOTE:$WORK/data/s4/ (symlinks kept)"
    "${RSYNC[@]}" "$ROOT/camargo_data/s4/" "$REMOTE:$WORK/data/s4/"
}
if [ $# -eq 0 ]; then set -- all; fi
for part in "$@"; do
    case "$part" in
        all) up_layout; up_scripts; up_configs ;;
        layout) up_layout ;;
        scripts) up_scripts ;;
        configs) up_configs ;;
        s4) up_s4 ;;
        *) echo "unknown part '$part' (layout, scripts, configs, s4, all)" >&2; exit 2 ;;
    esac
done
echo "upload done ($*)"
