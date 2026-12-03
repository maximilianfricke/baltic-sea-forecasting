#!/usr/bin/env bash
# Submit one graph-model benchmark or equivalence check to the ETH student cluster.
set -euo pipefail

die() { echo "$*" >&2; exit 1; }
[[ $# == 2 || $# == 3 ]] || die "Usage: bash jobs/submit_transformer.sh 1|2|4|all full|check [graph_transformer|interaction], or 4 compare"
selection=$1
phase=$2
case "$selection" in
    1|2|4|all) ;;
    *) die "Expected 1, 2, 4 or all." ;;
esac
case "$phase" in
    full) ;;
    compare) [[ $selection == 4 && $# == 2 ]] || die "Use '4 compare' for both H64 models on four GPUs." ;;
    check) [[ $selection == 2 || $selection == 4 ]] || die "The distributed check takes 2 or 4 GPUs." ;;
    *) die "Expected 'full', 'check' or 'compare'." ;;
esac

# A launcher read from stdin leaves the benchmark checkout at its original commit.
if [[ -n ${BASH_SOURCE[0]:-} ]]; then
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
else
    cd "$(git rev-parse --show-toplevel)"
fi
export NJORD_DATA_ROOT="${NJORD_DATA_ROOT:-/scratch/users/$USER/baltic-sea-forecasting-data/physical_repeat_16}"
export NJORD_RUN_DIR="${NJORD_RUN_DIR:-/scratch/users/$USER/transformer-ar4-1deg}"
export NJORD_PARTITIONS_DIR="$NJORD_RUN_DIR/partitions/1deg"
model=${3-graph_transformer}
case "$model" in
    graph_transformer) job_name=transformer ;;
    interaction)
        job_name=interaction
        NJORD_RUN_DIR="$NJORD_RUN_DIR/interaction"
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

if [[ $selection != 1 ]]; then
    [[ -d "$NJORD_PARTITIONS_DIR" ]] || die "Missing weighted partitions at $NJORD_PARTITIONS_DIR (see README_E.md)."
fi

if ! type module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
module load "${NJORD_CUDA_MODULE:-cuda/12.6.3}"
mkdir -p "$NJORD_RUN_DIR"
echo "Run directory: $NJORD_RUN_DIR"
submit_job() {
    local gpus=$1 stage=$2 account=dphpc
    shift 2
    [[ $gpus == 1 ]] || account=dphpc_4gpu
    local -a job options
    options=(--account="$account" --gpus="1080ti:$gpus" --cpus-per-task="$((2 * gpus))"
             --job-name="$job_name-$stage-${gpus}g" --output="$NJORD_RUN_DIR/slurm-%j.log" --export=ALL)
    if [[ $selection == all ]]; then
        options+=(--parsable)
        if [[ -n $predecessor ]]; then
            options+=(--dependency="afterok:$predecessor" --kill-on-invalid-dep=yes)
        fi
    fi
    if [[ $stage == compare ]]; then
        sbatch "${options[@]}" dphpc/pnemo/bench.sbatch 4 compare
        return
    elif [[ $stage == full ]]; then
        job=(dphpc/pnemo/bench.sbatch "$gpus" full)
    else
        job=(dphpc/pnemo/equivalence.sbatch "$gpus")
    fi
    sbatch "${options[@]}" "${job[@]}" --mesh-variant "$model" "$@"
}

if [[ $selection != all ]]; then
    set --
    if [[ $selection != 1 && $phase == full ]]; then
        k1_dir=$(reference_dir 1 "${K1_JOB:-}")
        set -- --reference-dir "$k1_dir"
        if [[ $selection == 4 ]]; then
            k2_dir=$(reference_dir 2 "${K2_JOB:-}")
            set -- "$@" --k2-reference-dir "$k2_dir"
        fi
    fi
    submit_job "$selection" "$phase" "$@"
    exit
fi

predecessor=
k1=${K1_JOB:-}
if [[ -n $k1 ]]; then
    [[ $k1 =~ ^[0-9]+$ ]] || die "K1_JOB must be a numeric Slurm job ID."
    if [[ ! -s "$NJORD_RUN_DIR/bench-full-k1-job$k1/summary.csv" ]]; then
        active_name=$(squeue --noheader --jobs="$k1" --user="$USER" --format=%j)
        [[ $active_name == "$job_name-full-1g" ]] || die "No active $job_name 1-GPU job or completed reference found for $k1."
        predecessor=$k1
    fi
fi
series=$(mktemp "$NJORD_RUN_DIR/series-XXXXXXXX")
echo "Series job list (GPU count, stage, job ID): $series"
queue_job() {
    local reply id
    reply=$(submit_job "$@") || die "Submission failed for $1 GPU(s), $2. Accepted jobs are listed in $series. $reply"
    id=$(awk -F ';' '$1 ~ /^[0-9]+$/ {print $1}' <<< "$reply")
    [[ $id =~ ^[0-9]+$ ]] || die "Unexpected sbatch reply for $1 GPU(s), $2: $reply. Check squeue before retrying."
    predecessor=$id
    printf '%s\t%s\t%s\n' "$1" "$2" "$id" | tee -a "$series"
}

if [[ -n $k1 ]]; then
    printf '1\tfull\t%s\n' "$k1" | tee -a "$series"
else
    queue_job 1 full
    k1=$predecessor
fi
k1_dir="$NJORD_RUN_DIR/bench-full-k1-job$k1"
queue_job 2 check
queue_job 2 full --reference-dir "$k1_dir"
k2_dir="$NJORD_RUN_DIR/bench-full-k2-job$predecessor"
queue_job 4 check
queue_job 4 full --reference-dir "$k1_dir" --k2-reference-dir "$k2_dir"
echo "Check later: sacct -X -j $(cut -f3 "$series" | paste -sd, -) --format=JobID,JobName%24,State,Elapsed,ExitCode"
printf 'Read results: cut -d, -f2-6,13-16 %q %q %q | column -t -s,\n' \
    "$k1_dir/summary.csv" "$k2_dir/summary.csv" "$NJORD_RUN_DIR/bench-full-k4-job$predecessor/summary.csv"
