#!/bin/bash
# Run a list of benchmark cases, one after another, in one allocation.
#
#   CASES=benchmarks/cases/scaling-1deg.txt sbatch benchmarks/matrix.sbatch
#   CASES="benchmarks/cases/a.txt benchmarks/cases/b.txt" sbatch ...  (several files)
#   CASES=... sbatch --account=dphpc --gpus=1080ti:1 --cpus-per-task=2 benchmarks/matrix.sbatch
#
# Every non-comment line of the CASES file is one case:
#
#   name gpus res width layers ar batch ckpt backend epochs strategies
#
#   gpus        GPUs used by the case (at most the allocation's)
#   res         1 (1°, paper-sized mesh) or 025 (0.25°, the paper's graph)
#   width       mesh width; grid and mesh-node widths are width/2 and the
#               grid-mesh edge width width/8, the paper's ratios
#   layers      decoder processor layers (encoder and prior: 1)
#   ar, batch   rollout steps in training, batch size
#   ckpt        1 or 0: gradient checkpointing
#   backend     physicsnemo or p2p, or a comma list (e.g. physicsnemo,p2p) to
#               run every strategy with each, interleaved in the same rounds
#   epochs      passes over the period (1°: 2 weeks, 0.25°: 1 week)
#   strategies  comma list for benchmarks/partitioning/sweep.py (3 shuffled,
#               interleaved rounds), or "original" for the unpartitioned
#               single-GPU model (neural_lam.graph_parallel_run --impl original)
#               or "launcher:STRATEGY" for our code through that same launcher
#               (one model per process, like "original")
#
# SWEEP_ARGS: extra sweep.py options for every partitioned case, e.g.
# "--phases --profile-steps 5" for a time breakdown.
#
# Results: benchmark_results/<case file name>/<name>/<job id>/. A case that fails (e.g. out of memory) is logged as
# FAILED and the next case runs.
#SBATCH --job-name=njord-matrix
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1080ti:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:20:00
#SBATCH --output=benchmark_results/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
. /etc/profile.d/modules.sh
module load cuda/12.6.3
PYTHON=${PYTHON:-/scratch/users/$USER/venvs/njord-pascal/bin/python}
DATA1=${DATA1:-/scratch/users/$USER/njord-data}
DATA025=${DATA025:-/scratch/users/$USER/njord-data-025/configs}
CASES=${CASES:?Set CASES to one or more case files}
REPS_DEFAULT=${REPS:-3}
export OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
git log --oneline -1
echo "cases: $CASES"
# GPU_LOG=1: log every GPU's clock, temperature, power and throttle reasons
# once a second to benchmark_results/gpu-<job id>.csv
if [[ ${GPU_LOG:-0} == 1 ]]; then
    nvidia-smi --query-gpu=timestamp,index,clocks.sm,temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active \
        --format=csv -l 1 > "benchmark_results/gpu-$SLURM_JOB_ID.csv" &
    trap "kill $! 2>/dev/null" EXIT
fi

for case_file in $CASES; do
STUDY=$(basename "$case_file" .txt)
# Capacity probes need one run per case
[[ $STUDY == capacity ]] && REPS=1 || REPS=$REPS_DEFAULT
grep -v -E '^\s*(#|$)' "$case_file" | while read -r name gpus res width layers ar batch ckpt backend epochs strategies; do
    out=benchmark_results/$STUDY/$name/$SLURM_JOB_ID
    mkdir -p "$out"
    if [[ $res == 1 ]]; then
        config=$DATA1/global_ocean_1.yaml graph=global_cluster_paper_1deg
        cost=neural_lam/graph_viewer/weights/paper_model_cluster_3level.json
        data=(--period 2w --warmup-steps 3 --preload)
    else
        config=$DATA025/analysis_ocean_30d.yaml graph=global_cluster_analysis
        cost=neural_lam/graph_viewer/weights/paper_model_cluster_3level_025.json
        data=(--period 1w --warmup-steps 2 --preload)
    fi
    "$PYTHON" -m neural_lam.known_graphs "$config" "$graph" >/dev/null 2>&1 < /dev/null
    flags=(--config_path "$config" --graph "$graph"
           --hidden_dim "$width" --hidden_dim_grid $((width / 2))
           --hidden_dim_mesh_nodes $((width / 2)) --hidden_dim_edge $((width / 8))
           --processor_layers "$layers" --encoder_processor_layers 1
           --prior_processor_layers 1 --batch_size "$batch"
           --ar_steps_train "$ar" --ar_steps_eval "$ar" --epochs "$epochs"
           --num_workers 0 --halo-backend "${backend%%,*}" "${data[@]}")
    backends=()
    [[ $backend == *,* ]] && backends=(--halo-backends "$backend")
    [[ $ckpt == 1 ]] && flags+=(--grad_checkpointing) || flags+=(--no-grad_checkpointing)
    echo "=== $name: $gpus GPUs, res $res, width $width, layers $layers, ar $ar, batch $batch, ckpt $ckpt, $backend, $strategies ($(date +%T))"
    devices=$(seq -s, 0 $((gpus - 1)))
    if [[ $strategies == original ]]; then
        CUDA_VISIBLE_DEVICES=$devices timeout "${CASE_TIMEOUT:-1500}" "$PYTHON" \
            -m torch.distributed.run --standalone --nproc_per_node=1 \
            -m neural_lam.graph_parallel_run --impl original --mode train \
            --metrics-json "$out/$name-original-rep1.json" "${flags[@]}" \
            > "$out/$name.log" 2>&1 < /dev/null
    elif [[ $strategies == launcher:* ]]; then
        # Our code through the same launcher and timing loop as "original":
        # one model in a fresh process
        CUDA_VISIBLE_DEVICES=$devices timeout "${CASE_TIMEOUT:-1500}" "$PYTHON" \
            -m torch.distributed.run --standalone --nproc_per_node="$gpus" \
            -m neural_lam.graph_parallel_run --impl parallel --mode train \
            --partition "${strategies#launcher:}" --partition-cost-model "$cost" \
            --metrics-json "$out/$name-launcher-rep1.json" "${flags[@]}" \
            > "$out/$name.log" 2>&1 < /dev/null
    else
        CUDA_VISIBLE_DEVICES=$devices timeout "${CASE_TIMEOUT:-1500}" "$PYTHON" \
            -m torch.distributed.run --standalone --nproc_per_node="$gpus" \
            -m benchmarks.partitioning.sweep --strategies "$strategies" \
            --reps "$REPS" --shuffle --cost "$cost" --out "$out" --tag "$name" "${backends[@]}" \
            ${SWEEP_ARGS:-} \
            --impl parallel --mode train "${flags[@]}" > "$out/$name.log" 2>&1 < /dev/null
    fi
    status=$?
    if grep -q -E "OutOfMemoryError|CUDA out of memory" "$out/$name.log"; then
        echo "=== $name FAILED: out of memory"
    elif [[ $status != 0 ]]; then
        echo "=== $name FAILED: exit $status"; grep -E "Error" "$out/$name.log" | tail -n 2
    else
        echo "=== $name done ($(ls "$out"/*.json | wc -l) runs)"
    fi
done
done
