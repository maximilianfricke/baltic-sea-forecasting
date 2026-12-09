#!/bin/bash
# 0.25° step-time fit: the real strategies plus synthetic partitions (noise,
# skew) that vary balance and traffic independently, 3 interleaved runs of
# 37 measured steps; then the fit, saved as the cost model's step_time.
#SBATCH --job-name=njord-f025
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
export CONFIG_PATH=$CONFIG025 GRAPH=global_cluster_analysis HIDDEN=64
export COST=neural_lam/graph_viewer/weights/global_cluster_analysis_h64.json
. benchmarks/partitioning/train_args.sh
OMP_NUM_THREADS=4 "$PYTHON" -m benchmarks.partitioning.synthetic "$CONFIG025" \
    "$GRAPH" "$COST" 4 "$OUT/synthetic" 2>&1 | grep "^syn"
SYN=$(ls "$OUT"/synthetic/*.npz | paste -sd, -)
STRATEGIES=${STRATEGIES:-rcb,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_metis,model_bands,model_refined}
TAG=h64-4gpu-physicsnemo-global_cluster_analysis
timeout 2400 "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m benchmarks.partitioning.sweep --strategies "$STRATEGIES,$SYN" --reps 3 \
    --cost "$COST" --out "$OUT" --tag "$TAG" \
    "${TRAIN[@]}" --period 1w --batch_size 1 --num_workers 0 --epochs 6 \
    --warmup-steps 5 > "$OUT/$TAG.log" 2>&1
echo "sweep exit $?"
grep -E "^metrics:|Error" "$OUT/$TAG.log" | sed 's/ -> .*analysis-/ /'
"$PYTHON" -m benchmarks.partitioning.analyse "$OUT" --tag "$TAG" \
    --config "$CONFIG025" --cost "$COST" --out "$OUT/summary-025-h64-4gpu.json" \
    --write-cost "$OUT/global_cluster_analysis_h64.json" 2>&1 | grep -v -E "^ |warn"
