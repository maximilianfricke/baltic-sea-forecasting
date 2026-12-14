#!/bin/bash -l
# Run both 24-hour forecasts on the same GPU, first as a memory probe.
#SBATCH --job-name=njord-200d-1g
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=njord-200d-1g-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
mode=${1:-h64}
if [[ ${SLURM_GPUS_ON_NODE:?} != 1 || $# -gt 1 || ( $mode != h64 && $mode != h32 && $mode != auto ) ]]; then
    echo "Expected one GPU. Usage: sbatch training_scripts/accuracy_200d.sbatch [h64|h32|auto]" >&2
    exit 2
fi

launch=(bash -l training_scripts/run_experiment.sbatch
        training_scripts/experiments/njord_200d_accuracy.yaml)
probe_root="/scratch/users/$USER/njord-results/accuracy-200d-probe"
probe() {
    echo "Stage 1/2 | memory probe | $width | four samples per split"
    "${launch[@]}" --window-limit 4 --epochs 1 --warmup-steps 1 \
        --study-dir "$probe_root-$width"
}

# Opt in to a narrower comparison only on a confirmed CUDA OOM in this probe.
width=h64
if [[ $mode == h32 ]]; then
    width=h32
elif ! probe; then
    if [[ $mode != auto ]] || ! compgen -G "$probe_root-h64/job-${SLURM_JOB_ID:?}/*/oom-rank-0.json" >/dev/null; then
        exit 1
    fi
    echo "H64 probe ran out of GPU memory. Retrying both models at H32."
    width=h32
fi

if [[ $width == h32 ]]; then
    launch+=(--hidden_dim 32 --hidden_dim_grid 16 --hidden_dim_mesh_nodes 16 --hidden_dim_edge 4)
    probe
fi

echo "Stage 2/2 | full comparison | $width | training from scratch"
exec "${launch[@]}"
