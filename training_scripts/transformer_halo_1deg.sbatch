#!/bin/bash -l
#SBATCH --job-name=njord-halo-1deg
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=njord-halo-1deg-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the Transformer worktree root}"
checkpoint=${1:?Pass the trained full transformer best.pt as the first argument}
data=${2:-/scratch/users/$USER/baltic-sea-forecasting-data/data/global_ocean_1.yaml}
[[ -r "$checkpoint" && -r "$data" ]] || { echo "Missing checkpoint or dataset YAML" >&2; exit 1; }
module load cuda/12.6.3
python="${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/njord-halo-${SLURM_JOB_ID}-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

for backend in reference physicsnemo p2p; do
    ranks=2
    if [[ "$backend" == reference ]]; then ranks=1; fi
    cpus=$((2 * ranks))
    srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$cpus" \
        --gpus="1080ti:$ranks" --cpu-bind=threads \
        "$python" neural_lam/cpu_affinity.py "$cpus" tests.transformer_halo_check \
        "$backend" "$scratch" --checkpoint "$checkpoint" --config_path "$data"
done
"$python" -m tests.transformer_halo_check compare "$scratch"
