#!/bin/bash
# Partition benchmark: training step time and peak memory of every partition
# strategy, interleaved in one launch (sweep.py), then the summary, the
# step-time fit (analyse.py) and the slide figures (figures.py).
#
# The paper's model (6 decoder processor layers, 1 encoder, 1 prior) on 4 GPUs,
# fp32, batch 1, one AR step, gradient checkpointing. CASE selects the data:
#   1deg  (default, the baseline) exact paper model: hidden 256, grid and mesh
#         128, grid-mesh edges 32; 1° data on a 3-level cluster mesh built to
#         the paper's sizes; plus synthetic partitions for the fit
#   025   0.25° data on the paper's own graph, all widths halved (the full
#         model does not fit in 4 x 11 GB at 0.25° in fp32)
#
#   sbatch benchmarks/partitioning/sweep.sbatch
#   CASE=025 sbatch benchmarks/partitioning/sweep.sbatch
#
# Optional: STRATEGIES (comma list; default all), REPS (default 3).
# Results: benchmark_results/partitioning/<configuration>/<job id>/.
#SBATCH --job-name=njord-partition-sweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:20:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
. /etc/profile.d/modules.sh
module load cuda/12.6.3
PYTHON=${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}
DATA1=${DATA1:-/scratch/users/$USER/njord-data}
DATA025=${DATA025:-/scratch/users/$USER/njord-data-025/configs}
COST=neural_lam/graph_viewer/weights/paper_model_cluster_3level.json
export OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1

case ${CASE:-1deg} in
    1deg)
        NAME=paper-model-1deg-paper-mesh
        CONFIG=$DATA1/global_ocean_1.yaml GRAPH=global_cluster_paper_1deg HALO_DIM=128
        WIDTHS=(--hidden_dim 256 --hidden_dim_grid 128 --hidden_dim_mesh_nodes 128 --hidden_dim_edge 32)
        DATA_ARGS=(--period 2w --warmup-steps 5)
        ALL=rcb,rcb_cost,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_rcb,mesh0_metis,mesh0_mtkahypar,model_bands,model_refined
        SETUP="Paper model (6 processor layers, widths 256/128/128/32), 1°, paper-sized cluster mesh, 4× GTX 1080 Ti, batch 1, grad. checkpointing"
        ;;
    025)
        NAME=paper-layers-half-width-025
        CONFIG=$DATA025/analysis_ocean_30d.yaml GRAPH=global_cluster_analysis HALO_DIM=64
        WIDTHS=(--hidden_dim 128 --hidden_dim_grid 64 --hidden_dim_mesh_nodes 64 --hidden_dim_edge 16)
        DATA_ARGS=(--period 1w --warmup-steps 3)
        ALL=rcb,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_metis,model_bands,model_refined
        SETUP="Paper layer counts at half width (128/64/64/16), 0.25°, paper's cluster mesh, 4× GTX 1080 Ti, batch 1, grad. checkpointing"
        ;;
    *) echo "CASE must be 1deg or 025" >&2; exit 2 ;;
esac
OUT=benchmark_results/partitioning/$NAME/$SLURM_JOB_ID
TAG=paper-4gpu-$GRAPH
CUSTOM=${STRATEGIES:+1}
STRATEGIES=${STRATEGIES:-$ALL}
mkdir -p "$OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
git log --oneline -1
echo "configuration: $NAME"

# The paper-sized 1° mesh is not shipped with the data: build it once.
if [[ ! -d $(dirname "$CONFIG")/graphs/$GRAPH && $GRAPH == global_cluster_paper_1deg ]]; then
    OMP_NUM_THREADS=8 "$PYTHON" -m neural_lam.create_global_graph --config_path "$CONFIG" \
        --name "$GRAPH" --type cluster --levels 3 \
        --grid_to_first_mesh_refinement 1.2537 --mesh_refinement_factor 4.0167 | tail -n 3
fi

# Synthetic partitions (shifted borders, random moves) spread balance and
# traffic for the step-time fit; only in the baseline.
if [[ ${CASE:-1deg} == 1deg && -z $CUSTOM ]]; then
    OMP_NUM_THREADS=4 "$PYTHON" -m benchmarks.partitioning.synthetic "$CONFIG" "$GRAPH" \
        "$COST" 4 "$OUT/synthetic" 2>&1 | grep "^syn"
    STRATEGIES="$STRATEGIES,$(ls "$OUT"/synthetic/*.npz | paste -sd, -)"
fi

echo "strategies: $STRATEGIES"
timeout 4500 "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m benchmarks.partitioning.sweep --strategies "$STRATEGIES" --reps "${REPS:-3}" \
    --cost "$COST" --out "$OUT" --tag "$TAG" \
    --impl parallel --mode train --config_path "$CONFIG" --graph "$GRAPH" "${WIDTHS[@]}" \
    --processor_layers 6 --encoder_processor_layers 1 --prior_processor_layers 1 \
    --batch_size 1 --ar_steps_train 1 --ar_steps_eval 1 --epochs 4 "${DATA_ARGS[@]}" \
    --num_workers 0 --preload --grad_checkpointing --halo-backend physicsnemo \
    > "$OUT/$TAG.log" 2>&1
echo "sweep exit $?"
grep -E "^metrics:|Error" "$OUT/$TAG.log" | sed 's/ -> .*'"$GRAPH"'-/ /'
"$PYTHON" -m benchmarks.partitioning.analyse "$OUT" --tag "$TAG" --config "$CONFIG" \
    --cost "$COST" --stat p20 --out "$OUT/summary.json" 2>&1 | grep -v -E "^ |warn"
"$PYTHON" -m benchmarks.partitioning.figures "$OUT/summary.json" "$OUT/figures" \
    "$SETUP" "$HALO_DIM"
