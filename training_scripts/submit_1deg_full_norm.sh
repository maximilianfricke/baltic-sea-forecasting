#!/usr/bin/env bash
# Two epochs of halo checks, then a longer one-GPU accuracy comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
epochs=${1:-200}
if [[ $# -gt 2 || ! $epochs =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash training_scripts/submit_1deg_full_norm.sh [epochs_per_model] [data_yaml]" >&2
    exit 2
fi
data=${2:-/scratch/users/$USER/baltic-sea-forecasting-data/data/global_ocean_1.yaml}
[[ -r "$data" ]] || { echo "Missing January dataset: $data" >&2; exit 1; }

submission=$(sbatch --parsable training_scripts/transformer_train_1deg.sbatch "$data")
# Slurm may append a cluster name or print site-specific notices.
check_id=$(printf '%s\n' "$submission" | awk -F ';' '$1 ~ /^[0-9]+$/ {print $1}')
if [[ ! $check_id =~ ^[0-9]+$ ]]; then
    echo "Cannot read the check job ID from: $submission" >&2
    exit 1
fi
echo "Submitted 1/2/4 GPU transformer check: $check_id"
sbatch --dependency="afterok:$check_id" --kill-on-invalid-dep=yes \
    --account=dphpc --gpus=1080ti:1 --cpus-per-task=2 --mem=24G --time=06:00:00 \
    --job-name=njord-1deg-full-norm --output=njord-1deg-full-norm-%j.out \
    training_scripts/run_experiment.sbatch training_scripts/experiments/njord_1deg_full_norm.yaml \
    --config_path "$data" --epochs "$epochs"
