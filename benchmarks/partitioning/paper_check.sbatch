#!/bin/bash
# Can main run the paper's global model? (1) load the Njord checkpoint into
# main's model strictly; (2) train the exact model at 0.25° on 4 GPUs (fp32,
# batch 1, one AR step, gradient checkpointing) and report peak memory.
#SBATCH --job-name=njord-paper
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
export PROC_LAYERS=6 ENC_LAYERS=1 PRIOR_LAYERS=1 HIDDEN_GRID=128 HIDDEN_MESH=128 HIDDEN_EDGE=32
export MODEL_TAG=paper-config
. benchmarks/partitioning/common.sh
CKPT=${CKPT:-/scratch/users/$USER/njord-data-025/njord_ckpt/njord.ckpt}
"$PYTHON" -m benchmarks.partitioning.load_checkpoint "$CKPT" "$CONFIG025" \
    global_cluster_analysis 2>&1 | grep -E "^(settings|parameters|missing|not in|shape|strict)|Error"
RUN_TIMEOUT=900
run fit-0.25-4gpu-rcb 4 --impl parallel --mode train --period 3d --epochs 2 \
    --warmup-steps 1 --config_path "$CONFIG025" --graph global_cluster_analysis \
    --hidden_dim 256 "${MODEL[@]}" --batch_size 1 --ar_steps_train 1 \
    --ar_steps_eval 1 --num_workers 0 --no-preload --grad_checkpointing \
    --partition rcb
grep -E "OutOfMemory|out of memory" "$OUT/fit-0.25-4gpu-rcb.log" | head -n 2
