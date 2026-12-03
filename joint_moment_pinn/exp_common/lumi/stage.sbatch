#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p small-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 02:00:00
#SBATCH -J exp_stage
#SBATCH -o logs/%x_%A_%a.out
#
# Follow-up experiments (exp_lowdata, exp_physinputs; camargo/PRE_SPEC.md A11, dimitrov D5): one array task =
# one chunk file (one config path per line) of CFGROOT/chunks/chunk_%03d.txt, run through run_config.py with
# NPAR runs at a time.  Same job script as dimitrov/scripts/lumi/stage.sbatch except that CFGROOT is required
# and names the chunk directory directly.  Submit from the work dir exactly the lines of submit.txt, e.g.
#   cd /scratch/PROJECT_ID/USERNAME/exp_pinn
#   sbatch --array=0-7 --export=ALL,CFGROOT=configs_lowdata,NPAR=3 scripts/lumi/stage.sbatch
# Resubmitting reruns only runs without <out>/done.txt.  Resubmit only after squeue shows no task of the
# earlier submission.

set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5

NPAR=${NPAR:-1}
if [ -z "${CFGROOT:-}" ]; then
    echo "CFGROOT (configs_lowdata or configs_physin) is required" >&2
    exit 2
fi
export NPAR     # train_sklearn.py reads NPAR to limit the HGB threads beside the GPU runs
# Model G convolution implementation: 'gemm', as in every Camargo and Dimitrov stage (camargo/PRE_SPEC.md A6 item 5)
if [ -n "${CAMARGO_TCN_CONV:-}" ] && [ "${CAMARGO_TCN_CONV}" != gemm ]; then
    echo "CAMARGO_TCN_CONV=${CAMARGO_TCN_CONV} refused: every G run uses gemm" >&2
    exit 2
fi
export CAMARGO_TCN_CONV=gemm
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "stage.sbatch must be submitted as an array job (--array=...)" >&2
    exit 2
fi
CHUNK=$(printf '%s/chunks/chunk_%03d.txt' "$CFGROOT" "$SLURM_ARRAY_TASK_ID")
if [ ! -f "$CHUNK" ]; then
    echo "missing chunk file $CHUNK (cwd $PWD)" >&2
    exit 2
fi

export MIOPEN_USER_DB_PATH="${CAMARGO_MIOPEN_BASE:-/tmp}/${USER}-miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "$MIOPEN_USER_DB_PATH"
mkdir -p logs

echo "start $(date -Is) host $(hostname) job ${SLURM_JOB_ID} array ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "npar ${NPAR} cfgroot ${CFGROOT} chunk ${CHUNK} ($(wc -l < "$CHUNK") configs) cwd ${PWD}"
cat "$CHUNK"
python -I -c "import torch; print('torch', torch.__version__, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

SECONDS=0
status=0
xargs -P ${NPAR:-1} -n 1 python -I scripts/run_config.py --root "$PWD" --config < "$CHUNK" || status=$?
echo "end $(date -Is) chunk ${CHUNK} xargs status ${status} (0 = every run ok or skipped) after ${SECONDS} s"
rm -rf "$MIOPEN_USER_DB_PATH"
exit $status
