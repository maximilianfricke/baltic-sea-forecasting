#!/bin/bash
# 0.25° global_cluster_analysis on 4 GPUs: partition sweep (training, hidden
# 64, batch 1) and the chunked hidden-256 forecast with barrier-synchronised
# step timing.
#SBATCH --job-name=njord-025
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
RUN_TIMEOUT=600
run forecast025-h256-4gpu-chunk65536-barrier 4 --mode forecast --period 1w \
    --warmup-steps 2 --config_path "$CONFIG025" --graph global_cluster_analysis \
    --ar_steps_train 1 --ar_steps_eval 1 --batch_size 1 --num_workers 2 \
    --no-preload --epochs 1 --impl parallel --partition lon_bands \
    --hidden_dim 256 --inference-chunk-rows 65536
export CONFIG_PATH=$CONFIG025 GRAPH=global_cluster_analysis HIDDEN=64
export COST=neural_lam/graph_viewer/weights/global_cluster_analysis_h64.json
. benchmarks/partitioning/train_args.sh
STRATEGIES=${STRATEGIES:-rcb,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_metis,model_bands,model_refined}
TAG=h64-4gpu-physicsnemo-global_cluster_analysis
timeout 2100 "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m benchmarks.partitioning.sweep --strategies "$STRATEGIES" --reps 2 \
    --cost "$COST" --out "$OUT" --tag "$TAG" \
    "${TRAIN[@]}" --period 3d --batch_size 1 --num_workers 0 --epochs 6 \
    --warmup-steps 3 > "$OUT/$TAG.log" 2>&1
echo "exit $?"
grep -E "^rep |^metrics:|Error" "$OUT/$TAG.log"
