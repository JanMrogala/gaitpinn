#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p small-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 03:00:00
#SBATCH -J camargo_stage
#SBATCH -o logs/%x_%A_%a.out
#
# One array task = one chunk file (one config path per line); NPAR runs share the task's GPU.
# Submit from the work dir with the range printed by make_configs.py, e.g.
#   cd /scratch/PROJECT_ID/USERNAME/camargo_pinn
#   sbatch --array=0-9 --export=ALL,STAGE=1,NPAR=3 scripts/lumi/stage.sbatch
# CFGROOT (default configs) is the configuration root: the second experiment (PRE_SPEC.md A7) runs
#   sbatch --array=... --export=ALL,STAGE=1,NPAR=3,CFGROOT=configs_a7 scripts/lumi/stage.sbatch
# whose chunk files name configs_a7/... paths and whose configs write to results_a7/.
# Resubmitting the same command reruns only runs without <results root>/<run>/done.txt (results/ for the
# first experiment, results_a7/ for the second; the root is the 'out' of each config).  Resubmit only
# after squeue shows no task of the earlier submission (run_config.py's .run.lock guard works only
# where the file system supports flock).

set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5

STAGE=${STAGE:-1}
NPAR=${NPAR:-3}
CFGROOT=${CFGROOT:-configs}
export STAGE NPAR     # train_sklearn.py reads NPAR to limit the HGB threads beside the GPU runs
# Model G convolution implementation, fixed 2026-10-20 from the pilot benchmark (job 23009961) before the
# stage-1 configs were generated (PRE_SPEC.md A6 items 2 and 5): 'gemm' (matrix products) was about 2.2x
# faster per training step than 'conv' (nn.Conv1d) and numerically equivalent; the smoke job 23009982
# finished both gemm pilot configs with rc 0.  train.py records the choice as tcn_conv_impl in metrics.json
# and in the resume fingerprint, so an interrupted run resumes only under the same implementation.  Any other
# value of CAMARGO_TCN_CONV in the submitting shell (--export=ALL) is refused; evaluate.py rejects G runs
# recorded with another implementation.
if [ -n "${CAMARGO_TCN_CONV:-}" ] && [ "${CAMARGO_TCN_CONV}" != gemm ]; then
    echo "CAMARGO_TCN_CONV=${CAMARGO_TCN_CONV} refused: every G run of stages 1 and 2 uses gemm (PRE_SPEC.md A6 item 5)" >&2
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
xargs -P ${NPAR:-3} -n 1 python -I scripts/run_config.py --root "$PWD" --config < "$CHUNK" || status=$?
echo "end $(date -Is) chunk ${CHUNK} xargs status ${status} (0 = every run ok or skipped) after ${SECONDS} s"
rm -rf "$MIOPEN_USER_DB_PATH"
exit $status
