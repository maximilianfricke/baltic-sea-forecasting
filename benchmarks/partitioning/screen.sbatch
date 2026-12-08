#!/bin/bash
# Quick screen: model_bands vs cost-balanced longitude bands (training, 4
# GPUs), plus 0.25° chunked inference on 4 GPUs and chunking overhead at h64.
#SBATCH --job-name=njord-screen
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:35:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
. benchmarks/partitioning/train_args.sh
for rep in 1 2; do
    for s in lon_bands_cost model_bands; do
        # shellcheck disable=SC2046
        run "train-h256-4gpu-$s-rep$rep" 4 "${TRAIN[@]}" $(strategy_args "$s")
    done
done
FORECAST=(--mode forecast --period 1w --warmup-steps 2 --config_path "$CONFIG025"
          --graph global_cluster_analysis --ar_steps_train 1 --ar_steps_eval 1
          --batch_size 1 --num_workers 2 --no-preload --epochs 1)
run forecast025-h256-4gpu-chunk65536 4 "${FORECAST[@]}" --impl parallel \
    --partition lon_bands --hidden_dim 256 --inference-chunk-rows 65536
run forecast025-h64-1gpu-unchunked 1 "${FORECAST[@]}" --impl original --hidden_dim 64
run forecast025-h64-1gpu-chunk65536 1 "${FORECAST[@]}" --impl original --hidden_dim 64 \
    --inference-chunk-rows 65536
