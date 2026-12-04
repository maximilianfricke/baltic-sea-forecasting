#!/bin/bash
# Create the Python environment for neural-lam, including graph-parallel
# message passing with PhysicsNeMo (exact versions from requirements.lock).
# Run from the repository root on a login node:
#   bash setup_env.sh                      # -> /scratch/users/$USER/venvs/njord-pascal
#   bash setup_env.sh /path/to/new/venv
# The run and check sbatch scripts use the default path (or set PYTHON=...).
set -euo pipefail

VENV=${1:-/scratch/users/$USER/venvs/njord-pascal}
if [[ -e $VENV ]]; then
    echo "$VENV already exists; remove it or pass another path." >&2
    exit 1
fi

python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
# --no-deps: install exactly the locked set. A full PhysicsNeMo dependency
# resolution would downgrade botocore and pull a torchvision build that does
# not match the CUDA 12.6 torch.
"$VENV/bin/python" -m pip install --no-deps -r requirements.lock
"$VENV/bin/python" -m pip install --no-deps -e .

"$VENV/bin/python" -c "
import torch, physicsnemo, neural_lam.graph_parallel
print('torch', torch.__version__, '| physicsnemo', physicsnemo.__version__)
print('environment ready:', '$VENV')"
