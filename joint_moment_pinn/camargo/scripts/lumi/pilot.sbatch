#!/bin/bash
#SBATCH -A PROJECT_ID
#SBATCH -p dev-g
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -t 00:45:00
#SBATCH -J camargo_pilot
#SBATCH -o logs/%x_%j.out
#
# Pilot: first bench_tcn.py (timed training and evaluation batches of the four TCN architectures
# on the full dataset, at most 12 min; writes pilot_results/bench_tcn/est_tcn.json for
# make_configs.py --estimates), then every configs/pilot/*.json (one small config per model) in
# turn, with --max-epochs 2 --max-frames 200000 --overwrite; outputs in pilot_results/ (never
# results/).
#   cd /scratch/PROJECT_ID/USERNAME/camargo_pinn && sbatch scripts/lumi/pilot.sbatch

set -o pipefail
module use /appl/local/csc/modulefiles
module load pytorch/2.5

export MIOPEN_USER_DB_PATH="${CAMARGO_MIOPEN_BASE:-/tmp}/${USER}-miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "$MIOPEN_USER_DB_PATH" pilot_results logs

echo "start $(date -Is) host $(hostname) job ${SLURM_JOB_ID} cwd ${PWD}"
python -I -c "import torch, numpy, sklearn; print('torch', torch.__version__, 'numpy', numpy.__version__, 'sklearn', sklearn.__version__, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

shopt -s nullglob
cfgs=(configs/pilot/*.json)
if [ ${#cfgs[@]} -eq 0 ]; then
    echo "no configs in configs/pilot (run make_configs.py --stage pilot and upload.sh configs)" >&2
    exit 2
fi
fail=0
timings=""
echo "===== TCN timing benchmark (bench_tcn.py)"
t0=$(date +%s)
python -I -B scripts/bench_tcn.py --dataset data/dataset_v1 --out pilot_results/bench_tcn --max-seconds 720
rc=$?
t1=$(date +%s)
[ $rc -eq 0 ] || fail=1
line=$(printf '%-34s rc %3d  wall %5d s' "bench_tcn" "$rc" "$((t1 - t0))")
echo "PILOT $line"
timings="${timings}${line}"$'\n'
for cfg in "${cfgs[@]}"; do
    name=$(basename "$cfg" .json)
    t0=$(date +%s)
    python -I scripts/run_config.py --root "$PWD" --config "$cfg" --max-epochs 2 --max-frames 200000 --overwrite
    rc=$?
    t1=$(date +%s)
    [ $rc -eq 0 ] || fail=1
    line=$(printf '%-34s rc %3d  wall %5d s' "$name" "$rc" "$((t1 - t0))")
    echo "PILOT $line"
    timings="${timings}${line}"$'\n'
done
echo "===== pilot timings (wall = whole run incl. data loading; see train_seconds below)"
printf '%s' "$timings"
python -I scripts/collect.py --results pilot_results --out pilot_results/runs.csv
rm -rf "$MIOPEN_USER_DB_PATH"
echo "end $(date -Is) failures ${fail}"
exit $fail
