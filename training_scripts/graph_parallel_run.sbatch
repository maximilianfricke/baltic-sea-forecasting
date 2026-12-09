#!/bin/bash
# Run Njord (GraphEFM), original or graph-parallel, on one node. Set the
# switches below as environment variables and the GPU count with --gpus, e.g.
#   IMPL=original sbatch --gpus=1 training_scripts/graph_parallel_run.sbatch
#   RES=0.25 AR=1 sbatch --gpus=4 training_scripts/graph_parallel_run.sbatch
# Default model: the paper's (6 decoder layers; widths 256/128/128/32) at 1°,
# all widths halved at 0.25° (the full model does not fit in 4 x 11 GB there).
# It needs about 8 GiB per GPU on 4 GPUs; one GPU needs a smaller model.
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
HIDDEN=${HIDDEN:-}           # mesh width (default 256 at 1°, 128 at 0.25°); grid,
HIDDEN_GRID=${HIDDEN_GRID:-} # mesh-node and edge widths default to 1/2, 1/2 and 1/8
HIDDEN_MESH=${HIDDEN_MESH:-} # of it, as in the paper
HIDDEN_EDGE=${HIDDEN_EDGE:-}
LAYERS=${LAYERS:-6}          # decoder processor layers (encoder and prior: 1)
BATCH=${BATCH:-1}            # batch size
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
    GRAPH=${GRAPH:-global_cluster_paper_1deg}  # paper's mesh sizes, built on first use
    HIDDEN=${HIDDEN:-256}
else
    CONFIG=$DATA/ocean_025/configs/global_ocean_1_4.yaml
    GRAPH=${GRAPH:-global_cluster_1_4_deg_20_refinement_3_levels}
    HIDDEN=${HIDDEN:-128}
fi
HIDDEN_GRID=${HIDDEN_GRID:-$((HIDDEN / 2))} HIDDEN_MESH=${HIDDEN_MESH:-$((HIDDEN / 2))}
HIDDEN_EDGE=${HIDDEN_EDGE:-$((HIDDEN / 8))}
# Default: the fastest split in the partition study (docs/partition-study.md),
# with the paper model's cost model, on the default 3-level cluster meshes:
# model_bands at 1°, model_refined at 0.25°. Plain RCB on other graphs.
if [[ -z $PARTITION ]]; then
    if [[ $GRAPH == global_cluster_paper_1deg ]]; then
        PARTITION=model_bands
        COST=${COST:-neural_lam/graph_viewer/weights/paper_model_cluster_3level.json}
    elif [[ $GRAPH == global_cluster_1_4_deg_20_refinement_3_levels ]]; then
        PARTITION=model_refined
        COST=${COST:-neural_lam/graph_viewer/weights/paper_model_cluster_3level_025.json}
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
    --hidden_dim_grid "$HIDDEN_GRID" --hidden_dim_mesh_nodes "$HIDDEN_MESH" \
    --hidden_dim_edge "$HIDDEN_EDGE" --processor_layers "$LAYERS" \
    --encoder_processor_layers 1 --prior_processor_layers 1 \
    --ar_steps_train "$AR" --ar_steps_eval "$AR" --epochs "$EPOCHS" \
    --batch_size "$BATCH" --num_workers 2 "$@"
