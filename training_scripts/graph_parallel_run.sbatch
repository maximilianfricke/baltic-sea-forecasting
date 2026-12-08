#!/bin/bash
# Run Njord (GraphEFM), original or graph-parallel, on one node. Set the
# switches below as environment variables and the GPU count with --gpus, e.g.
#   IMPL=original sbatch --gpus=1 training_scripts/graph_parallel_run.sbatch
#   RES=0.25 AR=1 HIDDEN=128 sbatch --gpus=4 training_scripts/graph_parallel_run.sbatch
#SBATCH --job-name=njord-run
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=njord-run-%j.out
set -euo pipefail

IMPL=${IMPL:-parallel}       # parallel | original (one GPU)
MODE=${MODE:-train}          # train | forecast
RES=${RES:-1}                # dataset resolution in degrees: 1 | 0.25
PERIOD=${PERIOD:-1w}         # forecast start times used: 3d, 2w, 1m, ...
AR=${AR:-4}                  # autoregressive steps: 1 | 4
HIDDEN=${HIDDEN:-64}         # hidden size
BATCH=${BATCH:-2}            # batch size
PRELOAD=${PRELOAD:-1}        # 1: whole period on the GPU before the loop
PARTITION=${PARTITION:-}     # strategy name (docs/graph-experiments.md) | owners.npz
COST=${COST:-}               # cost model for model_* strategies and balanced rcb/lon_bands
CKPT=${CKPT:-1}              # gradient checkpointing: 1 | 0
EPOCHS=${EPOCHS:-1}
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}

PYTHON=${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}
DATA=${DATA:-/scratch/users/$USER/njord-data}
if [[ $RES == 1 ]]; then
    CONFIG=$DATA/sample_data/global_ocean_1.yaml
    GRAPH=${GRAPH:-global_hierarchical_graph}
else
    CONFIG=$DATA/ocean_025/configs/global_ocean_1_4.yaml
    GRAPH=${GRAPH:-global_cluster_1_4_deg_20_refinement_3_levels}
fi
# Default: the study's fastest split where a matching cost model ships (the 1°
# hierarchical graph with the default model), plain RCB otherwise
if [[ -z $PARTITION ]]; then
    if [[ $GRAPH == global_hierarchical_graph ]]; then
        PARTITION=model_bands
        COST=${COST:-neural_lam/graph_viewer/weights/global_hierarchical_graph_base.json}
    else
        PARTITION=rcb
    fi
fi
FLAGS=()
[[ -n $COST ]] && FLAGS+=(--partition-cost-model "$COST")
[[ $PRELOAD == 1 ]] && FLAGS+=(--preload)
[[ $CKPT == 1 ]] && FLAGS+=(--grad_checkpointing)
export OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
    -m neural_lam.graph_parallel_run \
    --impl "$IMPL" --mode "$MODE" --period "$PERIOD" \
    --partition "$PARTITION" "${FLAGS[@]}" \
    --config_path "$CONFIG" --graph "$GRAPH" --hidden_dim "$HIDDEN" \
    --ar_steps_train "$AR" --ar_steps_eval "$AR" --epochs "$EPOCHS" \
    --batch_size "$BATCH" --num_workers 2 "$@"
