#!/bin/bash
# All strategies in one launch (see sweep.py). Environment: STRATEGIES, REPS,
# GPUS, HIDDEN, GRAPH, BACKEND, EPOCHS, TAG, MODEL_COST, CONFIG (1 or 025).
#   sbatch benchmarks/partitioning/sweep.sbatch
#SBATCH --job-name=njord-sweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=benchmark_results/partitioning/slurm-%j.out
. benchmarks/partitioning/common.sh
. benchmarks/partitioning/train_args.sh
STRATEGIES=${STRATEGIES:-rcb,rcb_cost,lon_bands,lon_bands_cost,per_layer_geo_rcb,chunks,mesh0_rcb,mesh0_metis,mesh0_mtkahypar,model_bands,model_refined}
GPUS=${GPUS:-4}
TAG=${TAG:-h${HIDDEN:-256}-${GPUS}gpu-${BACKEND:-physicsnemo}-${GRAPH:-global_hierarchical_graph}}

echo "strategies: $STRATEGIES; reps ${REPS:-4}; tag $TAG"
CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((GPUS - 1))) timeout "${RUN_TIMEOUT:-2280}" \
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
    -m benchmarks.partitioning.sweep --strategies "$STRATEGIES" --reps "${REPS:-4}" \
    --cost "${MODEL_COST:-$COST}" --out "$OUT" --tag "$TAG" \
    "${TRAIN[@]}" --epochs "${EPOCHS:-10}" --warmup-steps "${WARMUP:-5}" ${EXTRA:-}\
    > "$OUT/$TAG.log" 2>&1
echo "exit $?"
grep -E "^rep |^metrics:|Error" "$OUT/$TAG.log"
