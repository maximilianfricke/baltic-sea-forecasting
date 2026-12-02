# Transformer benchmark

Run from your own checkout of the `Transformer` branch. Use the same checkout
and exported variables for the whole experiment. The input is a prepared 1°
Njord dataset with the ocean and atmosphere MDP YAMLs, their Zarr stores and
`graphs/global_hierarchical_graph` under the dataset directory.

## Select your data and run directory

The paths below follow the existing personal Njord cluster setup. Set
`NJORD_DATA_ROOT` to your own 1° directory if it has a different location.
The `physical_repeat_16` dataset repeats the January sequence for timing.

```bash
export NJORD_DATA_ROOT="/scratch/users/$USER/baltic-sea-forecasting-data/physical_repeat_16"
export NJORD_RUN_DIR="$(mktemp -d "/scratch/users/$USER/transformer.XXXXXXXX")"
export NJORD_VENV="$PWD/.venv"
test -r "$NJORD_DATA_ROOT/global_ocean_1.yaml"
echo "$NJORD_RUN_DIR"
```

Use your own project environment with CUDA-enabled PyTorch and PyTorch
Geometric. Load the CUDA module appropriate to that environment before
submission. Multi-GPU partition preparation also needs PyMetis and
Mt-KaHyPar (tested APIs: `pymetis==2025.2.2`, `mtkahypar==1.7.1`).
The distributed adapter uses the PhysicsNeMo code shipped with the checkout.

## One GPU

Submit the single-GPU run first. It reads your global data and writes its
own loss and timing references. It can run before any partitions exist.

```bash
sbatch --gpus=1 --cpus-per-task=2 --output="$NJORD_RUN_DIR/slurm-%j.log" \
  dphpc/pnemo/bench.sbatch 1 full
```

Specify your Slurm account, GPU type and partition as required by your
allocation. If assigned a specific compute node, add `--nodelist` with its
name to each submission. Each job uses one allocated node and the requested
number of visible GPUs. Use comparable hardware for scaling measurements.
The job directory is `$NJORD_RUN_DIR/bench-full-k1-job<job ID>`.
It contains `bench.csv`, `summary.csv`, `raw_steps.csv`, the loss references
and the input path in `metadata.json`.

## Two and four GPUs

Prepare the weighted partitions once in your own CPU allocation, with the
same environment variables. Allow space for one copy of the rank data per
partitioner and GPU count. This builds owner maps and rank files from your
graph and Zarr data. The audit checks node coverage and edge order against
that graph.

```bash
"$NJORD_VENV/bin/python" -m dphpc.pnemo.reweight --variant weighted --write-ranks
```

For each GPU count, run the numerical check first. It compares the
distributed Transformer with a fresh single-device instance on the same batch.

```bash
sbatch --gpus=2 --cpus-per-task=4 --output="$NJORD_RUN_DIR/slurm-%j.log" \
  dphpc/pnemo/equivalence.sbatch 2
sbatch --gpus=4 --cpus-per-task=8 --output="$NJORD_RUN_DIR/slurm-%j.log" \
  dphpc/pnemo/equivalence.sbatch 4
```

After the corresponding check passes and your one-GPU benchmark finishes,
set `K1_JOB` to your one-GPU job ID. After your two-GPU benchmark finishes,
set `K2_JOB` to its job ID for the four-GPU run.

```bash
sbatch --gpus=2 --cpus-per-task=4 --output="$NJORD_RUN_DIR/slurm-%j.log" \
  dphpc/pnemo/bench.sbatch 2 full \
  --reference-dir "$NJORD_RUN_DIR/bench-full-k1-job${K1_JOB:?set your one-GPU job ID}"
```

```bash
sbatch --gpus=4 --cpus-per-task=8 --output="$NJORD_RUN_DIR/slurm-%j.log" \
  dphpc/pnemo/bench.sbatch 4 full \
  --reference-dir "$NJORD_RUN_DIR/bench-full-k1-job${K1_JOB:?set your one-GPU job ID}" \
  --k2-reference-dir "$NJORD_RUN_DIR/bench-full-k2-job${K2_JOB:?set your two-GPU job ID}"
```

## Model and workload

Both submission scripts select `graph_transformer`. Its 18 graph layers at
the benchmark settings use node-only PyG `TransformerConv` with four heads
for grid-to-mesh, within-mesh, cross-level and mesh-to-grid operations.
The edge list defines the neighborhood. PhysicsNeMo handles the halo exchange
between GPU ranks. Each rank trains on its own slice of your dataset.

The benchmark uses batch size 2, four autoregressive steps, two decoder
processor layers, seed 42, five warm-up steps and 20 measured steps per
case. The sweep includes H64, H128 and H256 cases. For a separate Interaction
Network baseline, use a fresh run directory and pass
`--mesh-variant interaction` to both job scripts.
