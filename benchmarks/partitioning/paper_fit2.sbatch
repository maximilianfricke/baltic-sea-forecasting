#!/bin/bash
# Fit test of the two remaining paper-like configurations on 4 GPUs (fp32,
# batch 1, one AR step, checkpointing), training with rcb:
#  (c) the exact paper model at 1° on a paper-sized 3-level cluster mesh;
#  (a) the paper's layers at 0.25° with all widths halved.
#SBATCH --job-name=njord-fit2
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
export PROC_LAYERS=6 ENC_LAYERS=1 PRIOR_LAYERS=1 HIDDEN_GRID=128 HIDDEN_MESH=128 HIDDEN_EDGE=32
export MODEL_TAG=paper-config-fit
. benchmarks/partitioning/common.sh
RUN_TIMEOUT=600
COMMON=(--impl parallel --mode train --epochs 2 --warmup-steps 1 --batch_size 1
        --ar_steps_train 1 --ar_steps_eval 1 --num_workers 0 --grad_checkpointing
        --partition rcb)
run fit-1deg-paper-4gpu 4 "${COMMON[@]}" --period 1w --preload \
    --config_path "$CONFIG1" --graph global_cluster_paper_1deg \
    --hidden_dim 256 "${MODEL[@]}"
run fit-0.25-half-width-4gpu 4 "${COMMON[@]}" --period 3d --no-preload \
    --config_path "$CONFIG025" --graph global_cluster_analysis \
    --hidden_dim 128 "${MODEL[@]}" --hidden_dim_grid 64 --hidden_dim_mesh_nodes 64 \
    --hidden_dim_edge 16
