#!/bin/bash
# Check that graph-parallel Njord matches the original single-GPU model, on one
# node with all allocated GPUs. Submit from the repository root:
#   sbatch training_scripts/graph_parallel_check.sbatch
#   RES=1 AR=1 HIDDEN=128 PARTITION=lon_bands sbatch --gpus=2 training_scripts/graph_parallel_check.sbatch
# 1. Exact check: loss, every gradient and a forecast in float64 and float32,
#    against the original model on each rank's own GPU.
# 2. Pipeline check: graph_parallel_run.sbatch with the same switches, original
#    on 1 GPU vs. parallel on all GPUs, comparing the loss of every step.
#SBATCH --job-name=njord-check
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=njord-check-%j.out
set -euo pipefail

PYTHON=${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}
DATA=${DATA:-/scratch/users/$USER/njord-data}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
export OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1 PERIOD=${PERIOD:-1w}

echo "== 1. Exact check, $GPUS GPUs"
for graph in global_hierarchical_graph global_cluster_graph; do
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
        tests/graph_parallel_check.py \
        --config_path "$DATA/sample_data/global_ocean_1.yaml" --graph "$graph" \
        --hidden_dim 16 --hidden_dim_grid 8 --hidden_dim_mesh_nodes 8 \
        --hidden_dim_edge 4 --processor_layers 2 --batch_size 2 \
        --ar_steps_train 2 --ar_steps_eval 2 --kl_beta 1 \
        --sample_obs_noise 1 --grad_checkpointing --num_workers 0
done

echo "== 2. Pipeline check, original (1 GPU) vs. parallel ($GPUS GPUs)"
out=$(mktemp -d)
run() {
    bash training_scripts/graph_parallel_run.sbatch |
        grep -E "^(train|forecast) epoch"
}
first_gpu=${CUDA_VISIBLE_DEVICES:-0}
CUDA_VISIBLE_DEVICES=${first_gpu%%,*} IMPL=original GPUS=1 run > "$out/original"
IMPL=parallel GPUS=$GPUS run > "$out/parallel"
[[ $(wc -l < "$out/original") == $(wc -l < "$out/parallel") ]]
paste -d " " "$out/original" "$out/parallel" | awk -v tol=1e-3 '
    {
        a = $6; b = $12; d = a > b ? a - b : b - a
        r = d == 0 ? 0 : d / (a < 0 ? -a : a)
        printf "%s %s %s %s %s original %s, parallel %s, rel. error %.1e\n",
            $1, $2, $3, $4, $5, a, b, r
        if (r > tol) bad = 1
    }
    END { if (bad || NR == 0) { print "FAILED"; exit 1 } print "OK" }'
