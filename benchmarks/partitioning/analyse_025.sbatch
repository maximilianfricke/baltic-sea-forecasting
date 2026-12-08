#!/bin/bash
# Run analyse.py for a 0.25° result directory (needs the 0.25° graph and
# datastore, which live on the cluster). Usage: JOB=<id> sbatch ...
#SBATCH --job-name=njord-analyse
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
OUT=benchmark_results/partitioning/2-layer-uniform-width/${JOB:?Set JOB}
. benchmarks/partitioning/common.sh
"$PYTHON" -m benchmarks.partitioning.analyse "$OUT" \
    --tag h64-4gpu-physicsnemo-global_cluster_analysis --config "$CONFIG025" \
    --cost neural_lam/graph_viewer/weights/global_cluster_analysis_h64.json \
    --out "$OUT/summary-025-h64-4gpu.json" 2>&1 | grep -v -E "^ |warn"
