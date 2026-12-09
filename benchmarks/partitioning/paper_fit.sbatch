#!/bin/bash
# Widest mesh-processing width (hidden_dim) at which the paper's model
# otherwise unchanged (grid and mesh nodes 128, edges 32, layers 6/1/1)
# trains at 0.25° on 4 GPUs in fp32, batch 1, one AR step, checkpointing.
#SBATCH --job-name=njord-fit
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
export PROC_LAYERS=6 ENC_LAYERS=1 PRIOR_LAYERS=1 HIDDEN_GRID=128 HIDDEN_MESH=128 HIDDEN_EDGE=32
export MODEL_TAG=paper-config-fit
. benchmarks/partitioning/common.sh
RUN_TIMEOUT=600
for hidden in ${WIDTHS:-224 192 160 128}; do
    run fit-0.25-4gpu-h$hidden 4 --impl parallel --mode train --period 3d --epochs 2 \
        --warmup-steps 1 --config_path "$CONFIG025" --graph global_cluster_analysis \
        --hidden_dim "$hidden" "${MODEL[@]}" --batch_size 1 --ar_steps_train 1 \
        --ar_steps_eval 1 --num_workers 0 --no-preload --grad_checkpointing \
        --partition rcb
done
