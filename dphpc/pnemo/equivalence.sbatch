#!/bin/bash
#SBATCH --job-name=njord-pnemo-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Transformer checkout}"
: "${NJORD_DATA_ROOT:?Set NJORD_DATA_ROOT to your dataset directory}"
: "${NJORD_RUN_DIR:?Set NJORD_RUN_DIR to your experiment directory}"
PYTHON="${NJORD_VENV:-$PWD/.venv}/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DASK_SCHEDULER=synchronous MLFLOW_DISABLE_AGENT_HINT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
K="${1:?Pass 2 or 4}"
shift
[[ "$K" == 2 || "$K" == 4 ]]
"$PYTHON" - "$K" <<'PY'
import sys,torch
K=int(sys.argv[1])
assert torch.cuda.is_available() and torch.cuda.device_count()==K
PY
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$K" \
    -m dphpc.pnemo.checks --backend nccl --hidden-dim 64 --processor-layers 2 \
    --batch-size 2 --mesh-variant graph_transformer "$@" \
    --config-path "$NJORD_DATA_ROOT/global_ocean_1.yaml" \
    --partitions "${NJORD_PARTITIONS_DIR:-$NJORD_RUN_DIR/partitions/1deg}" \
    --output "$NJORD_RUN_DIR/equivalence-k${K}-job${SLURM_JOB_ID}.json"
