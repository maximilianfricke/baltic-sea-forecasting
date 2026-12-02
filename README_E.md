# Package E reproduction

The original reproduction on branch `nils-pnemo` uses the model from
`global-model` at `76b30d7`. Raw measurements and generated figures belong outside git in
`package-e-results` (extract `package-e-results.tar.gz` there).

Environment: Python 3.12, torch 2.14.1+cu126, CUDA 12.6, NCCL 2.29.3,
PyG 2.3.1, PyMetis 2025.2.2, Mt-KaHyPar 1.7.1; driver 580.178.04.
The cluster environment is `/scratch/users/nrottstegge/venvs/njord-pascal`.
Install the base project dependencies, then `pip install -r dphpc/pnemo/requirements.txt`.
PhysicsNeMo 2.3.0 is vendored: only imports changed; see its `SOURCE.json`
and `LICENSE.txt`. Installing the full PhysicsNeMo package is unnecessary.

## Order

From a fresh checkout, with the original 1-degree dataset and graph at
`/scratch/users/nrottstegge/njord-data/sample_data`:

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DASK_SCHEDULER=synchronous MLFLOW_DISABLE_AGENT_HINT=1
PY=/scratch/users/$USER/venvs/njord-pascal/bin/python
# CPU: regenerate maps, compare every node-array hash, audit, write rank data.
"$PY" -m dphpc.pnemo.reweight --write-ranks
mkdir -p dphpc/pnemo/results
# GPU: submit yourself; wait for both equivalence jobs before benchmarks.
sbatch --account=dphpc_4gpu --gpus=1080ti:2 dphpc/pnemo/equivalence.sbatch 2
sbatch --account=dphpc_4gpu --gpus=1080ti:4 dphpc/pnemo/equivalence.sbatch 4
```

Then submit `dphpc/pnemo/bench.sbatch 1 full`, `2 full`, `4 full` in that
order (accounts `dphpc`, `dphpc_4gpu`, `dphpc_4gpu`; respectively 1, 2, 4
`1080ti` GPUs; limits 30, 60, 60 minutes). Pass the completed K=1 directory
as `--reference-dir` to K=2/4 and K=2 as `--k2-reference-dir` to K=4.
Submit `bench.sbatch 2 balance` and `4 balance`, each with
`--partitions-dir partitions/1deg-unweighted --reference-dir <K1-full-directory>`.
Use `--nodelist=studgpu-node02` for the original placement. Outputs are
`dphpc/pnemo/results/bench-<stage>-k<K>-job<JOBID>`.
On the Transformer branch the driver checks for committed benchmark and model
code (`dphpc/` and `neural_lam/`). Full-run loss references must come
from the same commit. Commit before submission and leave files untouched.

CPU analysis of the archived final measurements:

```bash
E=/absolute/path/to/package-e-results
"$PY" -m dphpc.pnemo.report "$E/measurements/5490" "$E/measurements/5491" \
  "$E/measurements/5492" --balance-results "$E/measurements/5497" \
  "$E/measurements/5498" --accounting "$E/report/job-accounting.txt" \
  --balance-accounting "$E/report/job-accounting-balance.txt" \
  --output dphpc/pnemo/results/report-full
"$PY" -m dphpc.pnemo.plot_partitions
```

The report validates the archived source commits (`1f09517`, `4a20e0d`).
Jobs 5437/5438: K=2/4 equivalence (outputs, forecast, loss, gradients, SGD,
resolved-gradient AdamW; inferred source commit `fd180da`). Jobs 5490–5492:
Tables 1–3 and Figures 1–3. Jobs 5497/5498: Table 4 and four additional
Figure 2 points. Ownership figures use the saved rank assignments.
This local worktree reuses existing rank data through an ignored `partitions`
symlink; fresh checkouts regenerate it. Owner maps are small committed NPZs; the generator verifies them before
writing data. Weighted/unweighted Mt-KaHyPar runs use separate processes,
as in the original preparation. Unweighted grid-imbalance warnings are expected.

## Limits

1-degree GraphEFM training, one node, GTX 1080 Ti, FP32, batch 2, AR4,
2 processor layers. H64 all four partitioners; H128/H256 only Mt-KaHyPar.
Four CPU-pinned batches cycle through 5 warmup + 20 measured steps.
Cached timing excludes loading/H2D and begins after sync/barrier; live timing
includes them. Rank maxima, median, 4-step-block/launch bootstrap (4,000,
seed 42), ratio-of-medians speedup. Single-launch CI: within_launch_only.
K=1 checkpoint early stop is on; K>1 fully recomputes. Retain outliers.
One separate profiler step supplies the compute bound; NCCL includes waiting.
One loader worker/rank, 2 CPUs/GPU. No overlap optimization, no prediction
for 0.25-degree graphs, other GPUs, multi-node runs or full training.

## PyG mesh comparison on the Transformer branch

Compare the full graph transformer with Nils' Interaction Network under the
same GraphEFM workload, partitions, PhysicsNeMo halo exchange and timing code
from `nils-pnemo` (`69939c9`). On the 1-degree benchmark graph at width 64:

| Model | Training option | Benchmark option | Parameters |
| --- | --- | --- | ---: |
| Full graph transformer | `--model graph_transformer` | `--mesh-variant graph_transformer` | 386,972 |
| Njord baseline | `--model graph_efm` | `--mesh-variant interaction` (default) | 645,020 |

The full model applies the node-only attention from kickoff slide 4 to all
18 graph layers in this setup, with four in the posterior encoder, four in the
learned prior and ten in the decoder. Grid-to-mesh, within-mesh,
fine-to-coarse, coarse-to-fine and mesh-to-grid all use the same four-head
PyTorch Geometric `TransformerConv`. The receiver supplies the query and
root term. Neighboring senders supply keys and values. The edge index defines
each receiver's neighborhood. The model reads node features and adjacency
only. On this graph each fine node has one incoming coarse-to-fine edge,
so its coarse sender receives attention weight one.

Nils' vendored NVIDIA PhysicsNeMo implementation provides the distributed
graph and differentiable halo exchange. Both models use the same partition
ownership, latent distributions, forecast objective and benchmark driver.
Checkpoints of the earlier full model with edge features can be used with
commit `7be5f1e`. Train the node-only model with fresh weights.

For reproducing earlier partial experiments, `--mesh-variant transformer`
selects decoder-only attention and `transformer_all_mesh` selects same-level
attention throughout. Their original flags and checkpoint layouts remain
supported. Benchmark JSON and CSV record the variant in `decoder_mesh_layer`.

Preview Nils' one-GPU schedule locally:

```bash
python -m dphpc.pnemo.bench --dry-run --K 1 --stage full --mesh-variant graph_transformer
```

With the rank data and cluster environment from the reproduction steps above,
run the numerical checks and then collect the one-GPU Transformer reference:

```bash
sbatch --account=dphpc_4gpu --gpus=1080ti:2 dphpc/pnemo/equivalence.sbatch 2 --mesh-variant graph_transformer
sbatch --account=dphpc_4gpu --gpus=1080ti:4 dphpc/pnemo/equivalence.sbatch 4 --mesh-variant graph_transformer
# After the checks pass:
sbatch --account=dphpc --gpus=1080ti:1 --time=00:30:00 dphpc/pnemo/bench.sbatch 1 full --mesh-variant graph_transformer
```

For two and four GPUs use the same option and job directories from the same
variant as references, following the order above. Run the same schedule with
`--mesh-variant interaction` for the baseline.
Compare step time and peak memory at matching width, GPU count, partitioner,
checkpointing and loader mode. The CSV includes the operator and parameter
count. Each architecture's speedup uses its own reference.
