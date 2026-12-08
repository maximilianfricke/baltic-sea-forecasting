#!/bin/bash
# 0.25°: model strategies with 0.25°-fitted coefficients (FIT: cost model
# written by f025.sbatch) against the same strategies with the November
# coefficients, the default and cost-balanced bands; 4 interleaved runs.
#   FIT=benchmark_results/main-study/<job>/global_cluster_analysis_h64.json sbatch ...
#SBATCH --job-name=njord-g025
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=benchmark_results/main-study/slurm-%j.out
. benchmarks/main_study/common.sh
export CONFIG_PATH=$CONFIG025 GRAPH=global_cluster_analysis HIDDEN=64
export COST=neural_lam/graph_viewer/weights/global_cluster_analysis_h64.json
. benchmarks/main_study/train_args.sh
STRATEGIES=rcb,lon_bands_cost,model_bands,model_refined,model_bands+fit025,model_refined+fit025
TAG=h64-4gpu-physicsnemo-global_cluster_analysis
timeout 2100 "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m benchmarks.main_study.sweep --strategies "$STRATEGIES" --reps 4 \
    --cost "$COST" --cost-variant "fit025=${FIT:?Set FIT}" --out "$OUT" --tag "$TAG" \
    "${TRAIN[@]}" --period 1w --batch_size 1 --num_workers 0 --epochs 6 \
    --warmup-steps 5 > "$OUT/$TAG.log" 2>&1
echo "sweep exit $?"
grep -E "^metrics:|Error" "$OUT/$TAG.log" | sed 's/ -> .*analysis-/ /'
"$PYTHON" -m benchmarks.main_study.analyse "$OUT" --tag "$TAG" \
    --config "$CONFIG025" --cost "$FIT" --out "$OUT/summary-025-h64-4gpu-fit.json" \
    2>&1 | grep -v -E "^ |warn"
