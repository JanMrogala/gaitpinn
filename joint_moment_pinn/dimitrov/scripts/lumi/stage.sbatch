#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p small-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 01:30:00
#SBATCH -J dimitrov_stage
#SBATCH -o logs/%x_%A_%a.out
#
# Dimitrov 2023 experiment: one array task = one chunk file (one config path per line), run one after the
# other (NPAR=1: every run has the GCD to itself, dimitrov/PRE_SPEC.md Amendment D4, so S1 wall seconds are
# exclusive single-GCD seconds).  Same job script as camargo/scripts/lumi/stage.sbatch (shorter wall time:
# the dataset is small).  Submit from the work dir exactly the line(s) printed by make_configs_dim.py, e.g.
#   cd /scratch/PROJECT_ID/USERNAME/dimitrov_pinn
#   sbatch --array=0-N --export=ALL,STAGE=1,NPAR=1 scripts/lumi/stage.sbatch
# CFGROOT (default configs) is the configuration root; its chunk files name the config paths and each config
# names its own results root ('out').  Resubmitting the same command reruns only runs without
# <results root>/<run>/done.txt.  Resubmit only after squeue shows no task of the earlier submission.

set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5

STAGE=${STAGE:-1}
NPAR=${NPAR:-1}
CFGROOT=${CFGROOT:-configs}
export STAGE NPAR     # train_sklearn.py reads NPAR to limit the HGB threads beside the GPU runs
# Model G convolution implementation: 'gemm', as in every Camargo stage (camargo/PRE_SPEC.md A6 item 5);
# evaluate.py rejects G runs recorded with another implementation.
if [ -n "${CAMARGO_TCN_CONV:-}" ] && [ "${CAMARGO_TCN_CONV}" != gemm ]; then
    echo "CAMARGO_TCN_CONV=${CAMARGO_TCN_CONV} refused: every G run uses gemm" >&2
    exit 2
fi
export CAMARGO_TCN_CONV=gemm
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "stage.sbatch must be submitted as an array job (--array=...)" >&2
    exit 2
fi
CHUNK=$(printf '%s/stage%s/chunks/chunk_%03d.txt' "$CFGROOT" "$STAGE" "$SLURM_ARRAY_TASK_ID")
if [ ! -f "$CHUNK" ]; then
    echo "missing chunk file $CHUNK (cwd $PWD)" >&2
    exit 2
fi

# MIOpen kernel database on node-local disk (shared home/scratch databases lock badly)
export MIOPEN_USER_DB_PATH="${CAMARGO_MIOPEN_BASE:-/tmp}/${USER}-miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "$MIOPEN_USER_DB_PATH"
mkdir -p results logs

echo "start $(date -Is) host $(hostname) job ${SLURM_JOB_ID} array ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "stage ${STAGE} npar ${NPAR} cfgroot ${CFGROOT} chunk ${CHUNK} ($(wc -l < "$CHUNK") configs) cwd ${PWD}"
cat "$CHUNK"
python -I -c "import torch; print('torch', torch.__version__, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

SECONDS=0
status=0
xargs -P ${NPAR:-1} -n 1 python -I scripts/run_config.py --root "$PWD" --config < "$CHUNK" || status=$?
echo "end $(date -Is) chunk ${CHUNK} xargs status ${status} (0 = every run ok or skipped) after ${SECONDS} s"
rm -rf "$MIOPEN_USER_DB_PATH"
exit $status
