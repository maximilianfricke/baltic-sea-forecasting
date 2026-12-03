# Transformer benchmark

Run from your own checkout of the `Transformer` branch. Use the same checkout
and exported variables for the whole experiment. The input is a prepared 1°
Njord dataset with the ocean and atmosphere MDP YAMLs, their Zarr stores and
`graphs/global_hierarchical_graph` under the dataset directory.

## Student-cluster setup

`jobs/submit_transformer.sh` submits individual jobs or the full series.
It uses the checkout's `.venv`, loads `cuda/12.6.3`, and requests two CPUs
per GTX 1080 Ti. One GPU uses the `dphpc` account, two or four use `dphpc_4gpu`.
It reads the January sequence repeated for timing from
`/scratch/users/$USER/baltic-sea-forecasting-data/physical_repeat_16`.
Results and partitions live under `/scratch/users/$USER/transformer-ar4-1deg`.
Each job's output name includes its Slurm job ID.

To use a different experiment directory or environment, export `NJORD_RUN_DIR`,
`NJORD_DATA_ROOT`, `NJORD_VENV` or `NJORD_CUDA_MODULE` before submission.
The project environment needs CUDA-enabled PyTorch and PyTorch Geometric.
Multi-GPU partition preparation also needs PyMetis and
Mt-KaHyPar (tested APIs: `pymetis==2025.2.2`, `mtkahypar==1.7.1`).
The distributed adapter uses the PhysicsNeMo code shipped with the checkout.

## One GPU

Submit the single-GPU run first. It reads your global data and writes its
own loss and timing references. It can run before any partitions exist.

```bash
bash jobs/submit_transformer.sh 1 full
```

The wrapper prints the run directory. The benchmark writes live progress to
`bench-full-k1-job<job ID>/job.log` under that directory.
The same job folder holds `bench.csv`, `summary.csv`, `raw_steps.csv`,
the loss references and the input path in `metadata.json`.

## Two and four GPUs

Prepare the weighted partitions once in your own CPU allocation, with the
same environment variables. Allow space for one copy of the rank data per
partitioner and GPU count. This builds owner maps and rank files from your
graph and Zarr data. The audit checks node coverage and edge order against
that graph.

```bash
export NJORD_DATA_ROOT="${NJORD_DATA_ROOT:-/scratch/users/$USER/baltic-sea-forecasting-data/physical_repeat_16}"
export NJORD_RUN_DIR="${NJORD_RUN_DIR:-/scratch/users/$USER/transformer-ar4-1deg}"
"${NJORD_VENV:-$PWD/.venv}/bin/python" -m dphpc.pnemo.reweight --variant weighted --write-ranks
```

For each GPU count, run the numerical check first. It compares the
distributed Transformer with a fresh single-device instance on the same batch.

```bash
bash jobs/submit_transformer.sh 2 check
bash jobs/submit_transformer.sh 4 check
```

Once the corresponding check passes, submit the full runs one at a time.
The two-GPU run needs the completed one-GPU run. The four-GPU run needs both.

```bash
bash jobs/submit_transformer.sh 2 full
```

```bash
bash jobs/submit_transformer.sh 4 full
```

When multiple completed references of the same GPU count exist in the run
directory, set `K1_JOB` or `K2_JOB` to the intended Slurm job ID.
The benchmark verifies the reference commit, architecture and data source.

### Compare both H64 models in one four-GPU allocation

```bash
bash jobs/submit_transformer.sh 4 compare
```

This job uses the existing weighted Mt-KaHyPar rank files, AR4, batch size 2,
checkpointing on, one loader worker per rank and prefetch factor 2. It checks
each model against its own fresh single-GPU loss. Both models then run cached
and live on the same four GPUs, twice per combination, in reverse order on
the second pass. Each launch has five warm-up and twenty measured steps.

All four ranks and their loader workers share the eight logical CPUs in the
Slurm allocation. Each worker reports its own initial and applied mask. The
parent reads back the worker's mask by PID after fetching data and, for live
loading, at both ends of the timed loop. Cached workers exit after preloading.
A mask mismatch aborts the comparison. These checks cover the main threads
of the rank and worker processes.

Under the run directory, `bench-compare-k4-job<job ID>/` holds `job.log`,
`summary.csv` (one row per model and input mode), `raw_steps.csv` and
`affinity.csv` (observed masks by case, rank, role, PID and phase).

## Model and workload

The default model is `graph_transformer`. Its 18 graph layers at
the benchmark settings use node-only PyG `TransformerConv` with four heads
for grid-to-mesh, within-mesh, cross-level and mesh-to-grid operations.
The edge list defines the neighborhood. PhysicsNeMo handles the halo exchange
between GPU ranks. Each rank trains on its own slice of your dataset.

The benchmark uses batch size 2, four autoregressive steps, two decoder
processor layers, seed 42, five warm-up steps and 20 measured steps per
case. Both models use the same sweep. One GPU times H64 and H128 and generates
the H256 loss reference. Two and four GPUs time all three widths, including
checkpointing on and off at H64 with cached batches and Mt-KaHyPar.

## Interaction Network

Append `interaction` to the usual command. The jobs read the same data and partitions as the Transformer
and write their own results and references under `$NJORD_RUN_DIR/interaction`.

To queue the whole series at once:

```bash
bash jobs/submit_transformer.sh all full interaction
```

If you already submitted the single-GPU run, set `K1_JOB` to its job ID
on that command. Slurm sequences the checks and benchmarks via `afterok`.
Keep the cluster checkout at the reference run's commit until the series
finishes. The launcher saves the five job IDs and prints a `sacct` command
that works after logging out. Each full job writes its own `summary.csv`
and `raw_steps.csv`; each check writes its equivalence JSON.

To submit individual jobs:

```bash
bash jobs/submit_transformer.sh 1 full interaction
bash jobs/submit_transformer.sh 2 check interaction
bash jobs/submit_transformer.sh 2 full interaction
bash jobs/submit_transformer.sh 4 check interaction
bash jobs/submit_transformer.sh 4 full interaction
```
