#!/bin/bash
# Training step time and peak memory of partition strategies on main.
# Strategies run back to back within each repetition (interleaved), so slow
# drift of the node affects all of them alike. Settings via environment:
#   STRATEGIES  labels, see strategy_args in train_args.sh
#   REPS (3), GPUS (4), HIDDEN (256), GRAPH, BACKEND (physicsnemo), TAG
#   sbatch --time=00:45:00 benchmarks/partitioning/compare.sbatch
#SBATCH --job-name=njord-compare
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
. benchmarks/partitioning/train_args.sh
STRATEGIES=${STRATEGIES:-rcb rcb_cost lon_bands lon_bands_cost per_layer_geo_rcb chunks mesh0_rcb mesh0_metis mesh0_mtkahypar model_bands}
GPUS=${GPUS:-4}
TAG=${TAG:-h${HIDDEN:-256}-${GPUS}gpu-${BACKEND:-physicsnemo}-${GRAPH:-global_hierarchical_graph}}
RUN_TIMEOUT=${RUN_TIMEOUT:-420}
echo "strategies: $STRATEGIES; reps ${REPS:-3}; tag $TAG"
for rep in $(seq 1 "${REPS:-3}"); do
    for s in $STRATEGIES; do
        # shellcheck disable=SC2046
        run "$TAG-$s-rep$rep" "$GPUS" "${TRAIN[@]}" $(strategy_args "$s")
    done
done
