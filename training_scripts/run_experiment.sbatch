#!/bin/bash -l
#SBATCH --job-name=njord
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=njord-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
experiment=training_scripts/experiments/base.yaml
if [[ $# -gt 0 && $1 != -* ]]; then
    experiment=$1
    shift
fi
module load cuda/12.6.3
python=.venv/bin/python
if [[ ! -x $python ]]; then
    python="/scratch/users/$USER/venvs/njord-pascal/bin/python"
fi

entrypoint=neural_lam.graph_parallel_run
if [[ ${1:-} == --check ]]; then
    entrypoint=tests.graph_parallel_check
    shift
fi

# One task owns the allocation. Its torchrun children inherit the same pool.
cpus=${SLURM_CPUS_PER_TASK:?Request CPUs for one Slurm task}
exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$cpus" \
    --gpus="${SLURM_GPUS_ON_NODE:?Request GPUs on one node}" --cpu-bind=threads \
    "$python" neural_lam/experiment_config.py "$experiment" "$cpus" "$entrypoint" "$@"
