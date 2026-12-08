#!/bin/bash
# Cost model of the 0.25° global_cluster_analysis graph (CPU, hidden 64; the
# model is in units of hidden_dim), same model settings as the study.
#SBATCH --job-name=njord-measure
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=benchmark_results/main-study/slurm-%j.out
. benchmarks/main_study/common.sh
OMP_NUM_THREADS=2 "$PYTHON" -m neural_lam.graph_viewer.measure_weights \
    --output "$OUT/global_cluster_analysis_h64.json" \
    --name "global_cluster_analysis, hidden 64, processor_layers 2" -- \
    --config_path "$CONFIG025" --model graph_efm --graph global_cluster_analysis \
    --hidden_dim 64 --processor_layers 2 --ar_steps_train 1 --ar_steps_eval 1 \
    --num_workers 0
echo "exit $?"
