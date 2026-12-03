#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p dev-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 00:20:00
#SBATCH -J camargo_smoke_gemm
#SBATCH -o logs/%x_%j.out
#
# GPU smoke test of the matrix-product convolutions of model G (CAMARGO_TCN_CONV=gemm): the two G
# pilot configs of configs/pilot_gemm/ (same hparams as configs/pilot/, outputs in pilot_results_gemm/
# so that the conv pilot runs are kept) with --max-epochs 2 --max-frames 200000 --overwrite.
#   cd /scratch/PROJECT_ID/USERNAME/camargo_pinn && sbatch scripts/lumi/smoke_gemm.sbatch

set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5
export CAMARGO_TCN_CONV=gemm
export MIOPEN_USER_DB_PATH="${CAMARGO_MIOPEN_BASE:-/tmp}/${USER}-miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "$MIOPEN_USER_DB_PATH" pilot_results_gemm logs

echo "start $(date -Is) host $(hostname) job ${SLURM_JOB_ID} cwd ${PWD} CAMARGO_TCN_CONV=${CAMARGO_TCN_CONV}"
shopt -s nullglob
cfgs=(configs/pilot_gemm/*.json)
if [ ${#cfgs[@]} -eq 0 ]; then echo "no configs in configs/pilot_gemm" >&2; exit 2; fi
fail=0
for cfg in "${cfgs[@]}"; do
    name=$(basename "$cfg" .json)
    t0=$(date +%s)
    python -I scripts/run_config.py --root "$PWD" --config "$cfg" --max-epochs 2 --max-frames 200000 --overwrite
    rc=$?
    t1=$(date +%s)
    [ $rc -eq 0 ] || fail=1
    printf 'SMOKE %-34s rc %3d  wall %5d s\n' "$name" "$rc" "$((t1 - t0))"
done
python -I scripts/collect.py --results pilot_results_gemm --out pilot_results_gemm/runs.csv
rm -rf "$MIOPEN_USER_DB_PATH"
echo "end $(date -Is) failures ${fail}"
exit $fail
