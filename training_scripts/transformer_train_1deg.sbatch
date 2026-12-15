#!/bin/bash -l
#SBATCH --job-name=njord-train-check
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=njord-train-check-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Transformer worktree root}"
data=${1:-/scratch/users/$USER/baltic-sea-forecasting-data/data/global_ocean_1.yaml}
[[ -r "$data" ]] || { echo "Missing 1-degree dataset YAML: $data" >&2; exit 1; }
module load cuda/12.6.3
python="${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}"
temp=$(mktemp -d "${TMPDIR:-/tmp}/njord-training-${SLURM_JOB_ID}-XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
report="/scratch/users/$USER/njord-results/halo-training-1deg/job-$SLURM_JOB_ID"
mkdir -p "$report"
for case in reference-1 physicsnemo-2 p2p-2 physicsnemo-4 p2p-4; do
    ranks=${case##*-}
    cpus=$((ranks * 2))
    srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$cpus" \
        --gpus="1080ti:$ranks" --cpu-bind=threads \
        "$python" neural_lam/cpu_affinity.py "$cpus" tests.transformer_training_check \
        "$case" "$temp" --config_path "$data"
done
"$python" -m tests.transformer_training_check compare "$temp" --report "$report/comparison.json"
