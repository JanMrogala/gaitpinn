#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p small-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 00:59:00
#SBATCH -J exp_transfer
#SBATCH -o logs/%x_%A.out
#
# exp_transfer (exp_transfer/PRE_SPEC.md): the 60 inference passes of configs_transfer/passes.txt, one after
# the other on one GCD (predict_transfer.py --passes).  Budget <= 1 GPU-hour (A11 item 5): the wall-time
# limit enforces it.  Submit from the work dir:
#   cd /scratch/PROJECT_ID/USERNAME/exp_pinn && sbatch scripts/lumi/transfer.sbatch
# Resubmitting skips passes whose out/done.txt exists.
set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5
export CAMARGO_TCN_CONV=gemm
export MIOPEN_USER_DB_PATH="${CAMARGO_MIOPEN_BASE:-/tmp}/${USER}-miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "$MIOPEN_USER_DB_PATH" logs results_transfer
PASSES=${PASSES:-configs_transfer/passes.txt}
echo "start $(date -Is) host $(hostname) job ${SLURM_JOB_ID} cwd ${PWD} passes ${PASSES} ($(grep -vc '^#' "$PASSES") lines)"
python -I -c "import torch; print('torch', torch.__version__, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
SECONDS=0
status=0
python -I scripts/predict_transfer.py --passes "$PASSES" --root "$PWD" --device cuda || status=$?
echo "end $(date -Is) status ${status} after ${SECONDS} s"
rm -rf "$MIOPEN_USER_DB_PATH"
exit $status
