#!/bin/bash
#SBATCH --job-name=njord-pnemo-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Transformer checkout}"
: "${NJORD_DATA_ROOT:?Set NJORD_DATA_ROOT to your dataset directory}"
: "${NJORD_RUN_DIR:?Set NJORD_RUN_DIR to your experiment directory}"
PYTHON="${NJORD_VENV:-$PWD/.venv}/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 DASK_SCHEDULER=synchronous MLFLOW_DISABLE_AGENT_HINT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
K="${1:?Pass 1, 2 or 4}"
[[ "$K" == 1 || "$K" == 2 || "$K" == 4 ]]
STAGE="${2:-full}"
[[ "$STAGE" == full || "$STAGE" == balance || ( "$STAGE" == compare && "$K" == 4 ) ]]
# Additional arguments (including --reference-dir) go directly to the driver.
shift "$(( $# >= 2 ? 2 : 1 ))"
RESULTS="$NJORD_RUN_DIR/bench-${STAGE}-k${K}-job${SLURM_JOB_ID}"
mkdir "$RESULTS"
exec >"$RESULTS/job.log" 2>&1
if [[ "$STAGE" == compare ]]; then
    # Capture the Slurm batch process's allowed CPUs before importing CUDA or torch.
    [[ "${SLURM_CPUS_PER_TASK:?}" == 8 ]]
    NJORD_SHARED_CPU_IDS=$("$PYTHON" -m dphpc.pnemo.shared_cpus)
    export NJORD_SHARED_CPU_IDS
    echo "Shared CPUs for all four ranks and their loaders: $NJORD_SHARED_CPU_IDS"
fi
"$PYTHON" - "$K" <<'PY'
import sys, torch
K = int(sys.argv[1])
assert torch.cuda.is_available() and torch.cuda.device_count() == K
PY
NJORD_BENCH_CONFIG="$("$PYTHON" -m dphpc.pnemo.stage_data --output "$RESULTS" \
    --config-path "$NJORD_DATA_ROOT/global_ocean_1.yaml")"
PARTITIONS="${NJORD_PARTITIONS_DIR:-$NJORD_RUN_DIR/partitions/1deg}"
if [[ "$STAGE" == balance ]]; then PARTITIONS+="-unweighted"; fi
"$PYTHON" -m dphpc.pnemo.bench --mesh-variant graph_transformer "$@" \
    --K "$K" --stage "$STAGE" --output "$RESULTS" \
    --partitions-dir "$PARTITIONS" --config-path "$NJORD_BENCH_CONFIG"
