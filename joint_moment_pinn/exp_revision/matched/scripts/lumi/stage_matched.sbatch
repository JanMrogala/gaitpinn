#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p small-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 02:00:00
#SBATCH -J exp_matched
#SBATCH -o logs/%x_%A_%a.out
#
# Matched physics-layer experiment (exp_revision/matched/PRE_SPEC.md 11.4 "LUMI", 16.13): one array task = one
# chunk file (one config path per line, relative to the work dir) of CFGROOT/chunks/chunk_%03d.txt, run through
# scripts_matched/run_config_matched.py with NPAR runs at a time on one GCD (NPAR 3 for the stage-1 MLP and the
# A/B diversity tasks, 1 otherwise; the submit.txt line sets it).  Copy of exp_pde_pinn/scripts/lumi/
# stage_pde.sbatch with the job name, the dispatcher and the CFGROOT check changed.  Submit from the work dir
# exactly the lines of configs_matched/<stage>/submit.txt, e.g.
#   cd /scratch/PROJECT_ID/USERNAME/exp_matched
#   sbatch -t 00:30:00 --array=0 --export=ALL,CFGROOT=configs_matched/k1a,NPAR=1 scripts_matched/lumi/stage_matched.sbatch
# The -t on the command line (per-task wall from make_configs_matched.py, 11.4) overrides the 02:00:00 above.
# A wave is submitted only when squeue --me lists no exp_matched task and project_matched.py passes (11.4).
# Resubmitting reruns only runs without <out>/done.txt (train_matched.py resumes from ckpt.pt); resubmit only after
# squeue shows no task of the earlier submission.  Append every job id to results/eval_files/jobs.txt (locally) as
#   <jobid>  # stage=<stage> fold=<ff> ... submitted <UTC>

set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5

NPAR=${NPAR:-1}
case "$NPAR" in
    1|3) ;;
    *) echo "NPAR=${NPAR} refused: the plan uses NPAR 1 or 3 (section 6 Packing)" >&2; exit 2 ;;
esac
if [ -z "${CFGROOT:-}" ]; then
    echo "CFGROOT (configs_matched/k1a, stage1, stage2, asp or div) is required" >&2
    exit 2
fi
case "$CFGROOT" in
    configs_matched/k1a|configs_matched/stage1|configs_matched/stage2|configs_matched/asp|configs_matched/div) ;;
    *) echo "CFGROOT=${CFGROOT} refused: must be configs_matched/<k1a|stage1|stage2|asp|div>" >&2; exit 2 ;;
esac
export NPAR
# TCN convolution implementation: 'gemm' in every run (PRE_SPEC section 6; camargo/PRE_SPEC.md A6 item 5)
if [ -n "${CAMARGO_TCN_CONV:-}" ] && [ "${CAMARGO_TCN_CONV}" != gemm ]; then
    echo "CAMARGO_TCN_CONV=${CAMARGO_TCN_CONV} refused: every run of this experiment uses gemm" >&2
    exit 2
fi
export CAMARGO_TCN_CONV=gemm
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "stage_matched.sbatch must be submitted as an array job (--array=...)" >&2
    exit 2
fi
CHUNK=$(printf '%s/chunks/chunk_%03d.txt' "$CFGROOT" "$SLURM_ARRAY_TASK_ID")
if [ ! -f "$CHUNK" ]; then
    echo "missing chunk file $CHUNK (cwd $PWD)" >&2
    exit 2
fi
if [ ! -f scripts_matched/run_config_matched.py ] || [ ! -f scripts_matched/train_matched.py ]; then
    echo "scripts_matched/run_config_matched.py or scripts_matched/train_matched.py missing (run upload_matched.sh scripts; cwd $PWD)" >&2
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
xargs -P "${NPAR:-1}" -n 1 python -I scripts_matched/run_config_matched.py --root "$PWD" --config < "$CHUNK" || status=$?
echo "end $(date -Is) chunk ${CHUNK} xargs status ${status} (0 = every run ok or skipped) after ${SECONDS} s"
rm -rf "$MIOPEN_USER_DB_PATH"
exit $status
