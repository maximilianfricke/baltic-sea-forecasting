#!/bin/bash
# Edge-chunked inference on main, 0.25° global_cluster_analysis, one GPU.
#   sbatch benchmarks/partitioning/chunk_check.sbatch
#SBATCH --job-name=njord-chunk
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
COMMON=(--impl original --mode forecast --period 1w --warmup-steps 2
        --config_path "$CONFIG025" --graph global_cluster_analysis
        --ar_steps_train 1 --ar_steps_eval 1 --batch_size 1 --num_workers 2
        --no-preload --epochs 1)
RUN_TIMEOUT=600
run h112-unchunked 1 "${COMMON[@]}" --hidden_dim 112
run h112-chunk65536 1 "${COMMON[@]}" --hidden_dim 112 --inference-chunk-rows 65536
run h128-unchunked 1 "${COMMON[@]}" --hidden_dim 128   # expected: out of memory
run h256-chunk65536 1 "${COMMON[@]}" --hidden_dim 256 --inference-chunk-rows 65536
run h256-chunk16384 1 "${COMMON[@]}" --hidden_dim 256 --inference-chunk-rows 16384
