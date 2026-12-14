#!/bin/bash -l
#SBATCH --job-name=njord-loading-h32
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=njord-loading-h32-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ ${SLURM_GPUS_ON_NODE:?} != 1 || ${SLURM_CPUS_PER_TASK:?} != 2 ]]; then
    echo "This experiment requires one GPU and two CPUs." >&2
    exit 2
fi
module load cuda/12.6.3
python="${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}"
exec srun --exact --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task=2 --cpu-bind=threads \
    "$python" -u -m benchmarks.data_loading.experiment
