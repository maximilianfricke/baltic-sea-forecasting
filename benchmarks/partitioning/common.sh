# Shared settings for the partition benchmark jobs. Source from a job script.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
. /etc/profile.d/modules.sh
module load cuda/12.6.3
PYTHON=${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}
DATA1=${DATA1:-/scratch/users/$USER/njord-data}
DATA025=${DATA025:-/scratch/users/$USER/njord-data-025/configs}
CONFIG1=$DATA1/global_ocean_1.yaml
CONFIG025=$DATA025/analysis_ocean_30d.yaml
# Model configuration of the training benchmarks. Results go to a folder named
# after it, so runs of different models sit side by side. The default is the
# partition study's model: 2 decoder layers, one width for everything.
PROC_LAYERS=${PROC_LAYERS:-2} ENC_LAYERS=${ENC_LAYERS:-1} PRIOR_LAYERS=${PRIOR_LAYERS:-1}
HIDDEN_GRID=${HIDDEN_GRID:-} HIDDEN_MESH=${HIDDEN_MESH:-} HIDDEN_EDGE=${HIDDEN_EDGE:-}
if [[ -z ${MODEL_TAG:-} ]]; then
    if [[ $PROC_LAYERS$ENC_LAYERS$PRIOR_LAYERS == 211 && -z $HIDDEN_GRID$HIDDEN_MESH$HIDDEN_EDGE ]]; then
        MODEL_TAG=2-layer-uniform-width
    else
        echo "Set MODEL_TAG to name this model configuration's results folder" >&2
        exit 2
    fi
fi
MODEL=(--processor_layers "$PROC_LAYERS" --encoder_processor_layers "$ENC_LAYERS"
       --prior_processor_layers "$PRIOR_LAYERS")
[[ -n $HIDDEN_GRID ]] && MODEL+=(--hidden_dim_grid "$HIDDEN_GRID")
[[ -n $HIDDEN_MESH ]] && MODEL+=(--hidden_dim_mesh_nodes "$HIDDEN_MESH")
[[ -n $HIDDEN_EDGE ]] && MODEL+=(--hidden_dim_edge "$HIDDEN_EDGE")
OUT=${OUT:-benchmark_results/partitioning/$MODEL_TAG/${SLURM_JOB_ID}}
mkdir -p "$OUT" benchmark_results/partitioning
echo "model: $MODEL_TAG (${MODEL[*]})"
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
