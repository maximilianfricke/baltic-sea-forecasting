#!/bin/bash
# Partition sweep with the paper's model on 4 GPUs (fp32, batch 1, one AR
# step, gradient checkpointing). CASE selects the configuration:
#   1deg  exact paper model, 1° grid, paper-sized 3-level cluster mesh
#         (global_cluster_paper_1deg), plus synthetic partitions for a fit
#   025   paper's graph and layers at 0.25°, all widths halved
#   CASE=1deg sbatch benchmarks/partitioning/paper_sweep.sbatch
#SBATCH --job-name=njord-paper-sweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:20:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
export PROC_LAYERS=6 ENC_LAYERS=1 PRIOR_LAYERS=1 HIDDEN_GRID=128 HIDDEN_MESH=128 HIDDEN_EDGE=32
case ${CASE:?Set CASE=1deg or CASE=025} in
    1deg) export MODEL_TAG=paper-model-1deg-paper-mesh CONFIG_KEY=1 GRAPH=global_cluster_paper_1deg HIDDEN=256 ;;
    025) export MODEL_TAG=paper-layers-half-width-025 CONFIG_KEY=025 GRAPH=global_cluster_analysis HIDDEN=128 ;;
esac
. benchmarks/partitioning/common.sh
export COST=neural_lam/graph_viewer/weights/paper_model_cluster_3level.json
. benchmarks/partitioning/train_args.sh
if [[ $CASE == 1deg ]]; then
    CONFIG_PATH=$CONFIG1
    DATA_ARGS=(--config_path "$CONFIG1" --period 2w --epochs 4 --warmup-steps 5 --preload)
    STRATEGIES=${STRATEGIES:-rcb,rcb_cost,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_rcb,mesh0_metis,mesh0_mtkahypar,model_bands,model_refined}
    OMP_NUM_THREADS=4 "$PYTHON" -m benchmarks.partitioning.synthetic "$CONFIG1" "$GRAPH" \
        "$COST" 4 "$OUT/synthetic" 2>&1 | grep "^syn"
    STRATEGIES="$STRATEGIES,$(ls "$OUT"/synthetic/*.npz | paste -sd, -)"
    WIDTHS=()
else
    CONFIG_PATH=$CONFIG025
    DATA_ARGS=(--config_path "$CONFIG025" --period 1w --epochs 4 --warmup-steps 3)
    STRATEGIES=${STRATEGIES:-rcb,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_metis,model_bands,model_refined}
    WIDTHS=(--hidden_dim_grid 64 --hidden_dim_mesh_nodes 64 --hidden_dim_edge 16)
fi
TAG=paper-4gpu-$GRAPH
echo "strategies: $STRATEGIES"
timeout 4500 "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m benchmarks.partitioning.sweep --strategies "$STRATEGIES" --reps "${REPS:-3}" \
    --cost "$COST" --out "$OUT" --tag "$TAG" \
    "${TRAIN[@]}" --graph "$GRAPH" "${DATA_ARGS[@]}" "${WIDTHS[@]}" \
    --batch_size 1 --num_workers 0 --grad_checkpointing > "$OUT/$TAG.log" 2>&1
echo "sweep exit $?"
grep -E "^metrics:|Error" "$OUT/$TAG.log" | sed 's/ -> .*'"$GRAPH"'-/ /'
"$PYTHON" -m benchmarks.partitioning.analyse "$OUT" --tag "$TAG" --config "$CONFIG_PATH" \
    --cost "$COST" --stat p20 --out "$OUT/summary.json" 2>&1 | grep -v -E "^ |warn"
