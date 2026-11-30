#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
. /etc/profile.d/modules.sh
module purge
module add cuda/12.6.3
PYTHON="$PWD/.venv/bin/python"
DATA_ROOT="/scratch/users/${USER}/baltic-sea-forecasting-data"
SOURCE="$DATA_ROOT/physical_repeat_16"
MODE="${MP_DATA_MODE:-shards}"
LAYOUT="geographic_rcb_ws${MP_GPUS}"
SHARD_SOURCE="$DATA_ROOT/partitioned/physical_repeat_16/$LAYOUT"
case "$MODE" in
    shards)
        if [[ ! -f "$SHARD_SOURCE/manifest.json" ]]; then
            echo "Missing Zarr shard manifest: $SHARD_SOURCE/manifest.json" >&2
            exit 2
        fi
        ;;
    original) ;;
    *) echo "MP_DATA_MODE must be shards or original" >&2; exit 2 ;;
esac
RESULTS="$PWD/benchmark_results/message-passing/${MP_PHASE}-${MP_GPUS}gpu-${SLURM_JOB_ID}"
mkdir -p "$RESULTS"
[[ -x "$PYTHON" && -f "$SOURCE/global_ocean_1.yaml" ]]

STAGED="$(mktemp -d "${TMPDIR:?Node-local TMPDIR is required}/njord-mp-${SLURM_JOB_ID}.XXXXXX")"
trap 'rm -rf -- "$STAGED"' EXIT
DATA="$STAGED/physical_repeat_16"
set --
echo "Staging Zarr data from $DATA_ROOT to $STAGED ($MODE)"
STAGE_START_NS="$(date +%s%N)"
rsync -a "$SOURCE/" "$DATA/"
if [[ "$MODE" == shards ]]; then
    mkdir -p "$STAGED/partitioned"
    rsync -a "$SHARD_SOURCE/" "$STAGED/partitioned/$LAYOUT/"
    set -- --shard-root "$STAGED/partitioned"
fi
STAGE_END_NS="$(date +%s%N)"
printf 'source=%s\nstaged_root=%s\ndata_mode=%s\nelapsed_ms=%s\n' \
    "$DATA_ROOT" "$STAGED" "$MODE" "$(((STAGE_END_NS - STAGE_START_NS) / 1000000))" \
    | tee "$RESULTS/staging.txt"

nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version --format=csv > "$RESULTS/gpus.csv"
nvidia-smi topo -m > "$RESULTS/topology.txt"
scontrol show job "$SLURM_JOB_ID" > "$RESULTS/allocation.txt"
LAUNCH=("$PYTHON")
case "${MP_CPU_POLICY:-inherited}" in
    inherited) ;;
    disjoint)
        CPUS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:?Missing CPU allocation}}"
        LAUNCH=(srun --exact --ntasks=1 --cpus-per-task="$CPUS" \
            --gpus="1080ti:$MP_GPUS" --cpu-bind=verbose,threads "$PYTHON")
        set -- "$@" --pin-cpus "$CPUS"
        ;;
    *) echo "MP_CPU_POLICY must be inherited or disjoint" >&2; exit 2 ;;
esac
"${LAUNCH[@]}" -m torch.distributed.run --standalone --nproc-per-node="$MP_GPUS" \
    -m message_passing.run --config-path "$DATA/global_ocean_1.yaml" \
    --hidden-dim "${MP_HIDDEN_DIM:-64}" \
    --workers "${MP_WORKERS:-1}" --warmup "$MP_WARMUP" --steps "$MP_STEPS" \
    --output "$RESULTS/result.json" "$@"
