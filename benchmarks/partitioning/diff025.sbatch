#!/bin/bash
# Do 0.25°-fitted coefficients change the model strategies' partitions?
#SBATCH --job-name=njord-diff
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
FIT=benchmark_results/partitioning/2-layer-uniform-width/10201/global_cluster_analysis_h64_fit025.json
for s in model_bands model_refined; do
    "$PYTHON" -m benchmarks.partitioning.owners_diff "$CONFIG025" global_cluster_analysis \
        "$s" "$FIT" "benchmark_results/partitioning/2-layer-uniform-width/10201/h64-4gpu-physicsnemo-global_cluster_analysis-$s-rep1.json.owners.npz" \
        2>&1 | grep -v -E "^ *(state|forcing|static|mask|train|val|test) *:|^The|^With|warn"
done
