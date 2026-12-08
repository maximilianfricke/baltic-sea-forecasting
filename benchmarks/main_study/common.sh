# Shared settings for the main-branch study jobs. Source from a job script.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
. /etc/profile.d/modules.sh
module load cuda/12.6.3
PYTHON=${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}
DATA1=${DATA1:-/scratch/users/$USER/njord-data}
DATA025=${DATA025:-/scratch/users/$USER/njord-data-025/configs}
CONFIG1=$DATA1/global_ocean_1.yaml
CONFIG025=$DATA025/analysis_ocean_30d.yaml
OUT=${OUT:-benchmark_results/main-study/${SLURM_JOB_ID}}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
git log --oneline -1

# run <label> <gpus> <runner args...>: one torchrun launch, log and metrics in $OUT
run() {
    local label=$1 gpus=$2
    shift 2
    local devices
    devices=$(seq -s, 0 $((gpus - 1)))
    echo "=== $label ($gpus GPUs) start $(date +%T)"
    CUDA_VISIBLE_DEVICES=$devices timeout "${RUN_TIMEOUT:-900}" "$PYTHON" \
        -m torch.distributed.run --standalone --nproc_per_node="$gpus" \
        -m neural_lam.graph_parallel_run --metrics-json "$OUT/$label.json" "$@" \
        > "$OUT/$label.log" 2>&1
    local status=$?
    grep -E "^metrics:|Error|error:" "$OUT/$label.log" | tail -n 3
    echo "=== $label exit $status $(date +%T)"
}
