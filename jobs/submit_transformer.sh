#!/usr/bin/env bash
# Submit one graph-model benchmark or equivalence check to the ETH student cluster.
set -euo pipefail

die() { echo "$*" >&2; exit 1; }
[[ $# == 2 || $# == 3 ]] || die "Usage: bash jobs/submit_transformer.sh 1|2|4 full|check [graph_transformer|interaction]"
gpus=$1
phase=$2
case "$gpus" in
    1) account=dphpc ;;
    2|4) account=dphpc_4gpu ;;
    *) die "Expected 1, 2 or 4 GPUs." ;;
esac
case "$phase" in
    full) job=(dphpc/pnemo/bench.sbatch "$gpus" full) ;;
    check)
        [[ $gpus != 1 ]] || die "The distributed equivalence check takes 2 or 4 GPUs. Use '1 full' for the reference."
        job=(dphpc/pnemo/equivalence.sbatch "$gpus") ;;
    *) die "Expected 'full' (benchmark) or 'check' (distributed equivalence)." ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export NJORD_DATA_ROOT="${NJORD_DATA_ROOT:-/scratch/users/$USER/baltic-sea-forecasting-data/physical_repeat_16}"
export NJORD_RUN_DIR="${NJORD_RUN_DIR:-/scratch/users/$USER/transformer-ar4-1deg}"
export NJORD_PARTITIONS_DIR="$NJORD_RUN_DIR/partitions/1deg"
case "${3-graph_transformer}" in
    graph_transformer) job_name=transformer ;;
    interaction)
        job_name=interaction
        NJORD_RUN_DIR="$NJORD_RUN_DIR/interaction"
        job+=(--mesh-variant interaction)
        ;;
    *) die "Expected graph_transformer or interaction." ;;
esac
export NJORD_VENV="${NJORD_VENV:-$PWD/.venv}"
[[ -x "$NJORD_VENV/bin/python" ]] || die "Missing Python: $NJORD_VENV/bin/python"
for input in global_ocean_1.yaml graphs/global_hierarchical_graph/mesh_features.pt; do
    [[ -r "$NJORD_DATA_ROOT/$input" ]] || die "Missing input: $NJORD_DATA_ROOT/$input"
done

# summary.csv is the last output of a full benchmark. With several references,
# let the caller choose the experiment rather than guessing from a timestamp.
reference_dir() {
    local size=$1 job_id=$2
    local -a summaries
    if [[ -n $job_id ]]; then
        [[ $job_id =~ ^[0-9]+$ ]] || die "K${size}_JOB must be a numeric Slurm job ID."
        summaries=("$NJORD_RUN_DIR/bench-full-k$size-job$job_id/summary.csv")
    else
        shopt -s nullglob
        summaries=("$NJORD_RUN_DIR"/bench-full-k"$size"-job*/summary.csv)
    fi
    (( ${#summaries[@]} == 1 )) || die "Expected one completed $size-GPU reference in $NJORD_RUN_DIR, found ${#summaries[@]}. Run '$size full' first or select a job with K${size}_JOB."
    [[ -s "${summaries[0]}" ]] || die "Missing benchmark summary: ${summaries[0]}"
    dirname "${summaries[0]}"
}

if [[ $gpus != 1 ]]; then
    [[ -d "$NJORD_PARTITIONS_DIR" ]] || die "Missing weighted partitions at $NJORD_PARTITIONS_DIR (see README_E.md)."
    if [[ $phase == full ]]; then
        k1_dir=$(reference_dir 1 "${K1_JOB:-}")
        job+=(--reference-dir "$k1_dir")
        if [[ $gpus == 4 ]]; then
            k2_dir=$(reference_dir 2 "${K2_JOB:-}")
            job+=(--k2-reference-dir "$k2_dir")
        fi
    fi
fi

if ! type module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
module load "${NJORD_CUDA_MODULE:-cuda/12.6.3}"
mkdir -p "$NJORD_RUN_DIR"
echo "Run directory: $NJORD_RUN_DIR"
exec sbatch --account="$account" --gpus="1080ti:$gpus" --cpus-per-task="$((2 * gpus))" \
    --job-name="$job_name-$phase-${gpus}g" --output="$NJORD_RUN_DIR/slurm-%j.log" \
    --export=ALL "${job[@]}"
