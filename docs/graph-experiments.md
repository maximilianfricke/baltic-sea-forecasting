# Running Njord graph experiments

One run YAML selects the dataset, model architecture, halo exchange backend and graph partition.
The same Slurm script can train one selected combination, run all four in sequence, or check
each selection against its unpartitioned reference model.

For the 200-day analysis subset, see [held-out training and benchmarking](njord-200d.md).

## Compare 24-hour forecast accuracy on one GPU

From the repository root, submit one job on the `dphpc` account:

```bash
sbatch training_scripts/accuracy_1deg.sbatch
```

The script looks for your original 1° January sample in your Njord scratch and
repository data directories. To specify a different location, pass the path to
your `global_ocean_1.yaml` as the only script argument. Keep the ocean and ERA5
Zarr stores next to the data YAML. The paper mesh is built there on first use.

The [accuracy preset](../training_scripts/experiments/njord_1deg_accuracy.yaml)
trains the Interaction Network and then the Graph Transformer on the same GPU.
Both use widths 64/32/32/8, six decoder processor layers, one encoder and one
prior processor layer, batch size one, one forecast step, seed 42 and 20 epochs.
With the January sample, the loader yields 11 training windows per epoch, five
validation windows and six test windows. Each model gets 220 optimizer updates.
The checkpoint with the lowest standardized validation MSE supplies the test
forecasts for January 25–30, 2023.

Read the two summary lines with `grep '^ACCURACY ' njord-accuracy-1g-JOBID.out`
after replacing `JOBID` with the Slurm job ID. Each line reports the model's
standardized test RMSE and the score of the last observed state carried forward
24 hours on the same cells and dates. The score pools squared errors over dates
and averages across physical variables before taking the square root. Both runs
should give the same persistence score. Under
`/scratch/users/$USER/njord-results/accuracy-1deg/job-JOBID/`, each model has
a `test_by_date.csv` with model and persistence errors for each test day and
variable in native and standardized units. Report this as an H64 January test
when showing it alongside the H256 runtime measurements.

## Configure your first run

Run the commands in this guide from the repository root. On the ETH cluster, run
`bash setup_env.sh` once to create your `njord-pascal` environment. By default,
`run_experiment.sbatch` uses `/scratch/users/$USER/venvs/njord-pascal/bin/python`.
To use another environment, specify its interpreter when submitting the job, for example
`PYTHON=/path/to/venv/bin/python sbatch training_scripts/run_experiment.sbatch`.
The environment includes PyTorch Geometric for graph attention and NVIDIA PhysicsNeMo for
its distributed backend. [Environment setup](../setup_env.sh)

Edit [training_scripts/experiments/base.yaml](../training_scripts/experiments/base.yaml).
Set `data.config_path` to your prepared Neural-LAM **data YAML**. An absolute path or a path
relative to the repository root works. Set `data.graph` to the graph directory name under
`graphs/` in that datastore. For example, these settings select one Transformer run with P2P:

```yaml
data:
  config_path: /path/to/your/global_ocean_1.yaml
  graph: global_hierarchical_graph
model:
  architecture: graph_transformer
parallel:
  halo_backend: p2p
  partition: rcb
run:
  combinations: single
```

This is an excerpt from the run YAML. The other settings in that file apply to every selected case.
By default the YAML trains the paper's model (6 decoder layers; widths 256 / 128 / 128 / 32) at
1° on a mesh with the paper's sizes, `global_cluster_paper_1deg`, which is built the first time
a run uses it. It needs 4 GPUs, about 8 GiB each, which is what `run_experiment.sbatch` requests.

| Setting | What it controls |
| --- | --- |
| `model.architecture` | `interaction_network` computes edge messages and aggregates them at receivers. `graph_transformer` applies PyG attention to adjacent nodes using the same edge lists. |
| `parallel.halo_backend` | `physicsnemo` uses NVIDIA's distributed graph, and `p2p` uses PyTorch send/receive operations. Both provide the remote sender features needed by the local graph layers. |
| `parallel.partition` | How nodes are assigned to GPUs; see [Choose a partition](#choose-a-partition). The resulting owner of each node is used by either backend. |
| `model.hidden_dim` and processor layers | Set the common width with `hidden_dim`. The YAML lists optional grid, mesh-node and edge width overrides. Set decoder depth with `processor_layers`, encoder depth with `encoder_processor_layers` and prior depth with `prior_processor_layers`. |
| Data and rollout | `run.period` selects forecast start times from the training split. `run.batch_size` and `data.num_workers` control batching and loading. `data.preload: true` places the selected batches on the devices before the loop. `run.ar_steps` sets the rollout length. |
| Training | `run.mode` selects `train` or `forecast`. The YAML also sets `run.epochs`, `run.seed` and `run.grad_checkpointing`. |
| Forecast memory | `run.inference_chunk_rows` (forecast mode, optional) evaluates MLPs and Interaction Network message passing in chunks of that many nodes or edges. The forecast is unchanged up to round-off, and peak memory falls from the largest edge set to one chunk: at 0.25° one GTX 1080 Ti forecasts with hidden 256 at `65536`. Graph Transformer attention is not chunked. |

## Choose a partition

`parallel.partition` takes the name of a registered strategy. The default run YAML trains the
paper's model at 1° and uses `model_bands` with the cost model measured for that model: in
the [partition study](partition-study.md) it was the fastest split at 1°, 8% faster than
`rcb`. At 0.25° use `model_refined` instead (the run script's default there): it was the
fastest at 0.25°, where `model_bands` came fifth, 1.1% behind. A cost model fits a model's
layer counts and width ratios and a graph's number of mesh levels; for anything else, measure
one with the [graph viewer](../neural_lam/graph_viewer/README.md) or use a strategy that needs
none. The runner's own default, without a YAML, stays `rcb`.

| Name | Assignment |
| --- | --- |
| `rcb` | Recursive coordinate bisection of the grid; mesh nodes follow the same borders. |
| `lon_bands` | Longitude bands, fitted on the grid; mesh nodes follow the same borders. |
| `per_layer_geo_rcb` | Every layer split on its own: north/south halves, then east/west (2 or 4 GPUs). |
| `chunks` | Contiguous node-ID ranges per layer (PhysicsNeMo's default split). |
| `mesh0_rcb`, `mesh0_metis`, `mesh0_mtkahypar` | Split mesh level 0, weighted by attached grid nodes; every other node joins its nearest mesh-0 node. `_unweighted` variants weight mesh nodes equally. METIS and Mt-KaHyPar need `pymetis` and `mtkahypar` (both in `requirements.lock`). |
| `model_bands` | Longitude bands with separate borders per layer, searched to minimise the modelled step time (span and halo traffic, see the [partition study](partition-study.md)). Needs a `cost_model`. The default at 1°. |
| `model_refined` | `model_bands`, then single nodes moved between GPUs while the modelled step time falls. Needs a `cost_model`. The default at 0.25°. Takes longer to compute (about 10 s at 1° and 60 s at 0.25°, against 5 s and 40 s for `model_bands`). |

By default `rcb` and `lon_bands` balance the number of grid nodes. Give them a cost model to
balance the modelled work of all layers instead (grid, mesh levels and the edges each node
receives):

```yaml
parallel:
  partition:
    method: lon_bands
    cost_model: neural_lam/graph_viewer/weights/global_hierarchical_graph_h256.json
```

This is the "Longitude bands" partition of the partition study: on 4 GPUs it reproduces the
measured owner file exactly. The cost model must match the graph; the shipped files are listed
in [`neural_lam/graph_viewer/weights/`](../neural_lam/graph_viewer/weights/), and
[the graph viewer](../neural_lam/graph_viewer/README.md) measures new ones and shows each
partition's work and halo traffic per GPU.

`model_bands` and `model_refined` take a cost model the same way and need one. Its optional
`step_time` section holds the fitted coefficients of the step-time model; without it, the
partition study's fit is used. The paper model's cost model carries the fit of the 1°
baseline; `paper_model_cluster_3level_025.json` is the same with the 0.25° fit, which the
run script uses at 0.25°. Only the ratio of the traffic and span coefficients changes the partition; it is
0.44 at 1° and 0.51 at 0.25° for the paper's model, against 0.66 in the default fit, and
the splits optimised for 0.66 are within 3 ms of the best possible under either fit.

## Submit one case or all four

Set `run.combinations: single` to use the architecture and backend in the YAML.
Set `run.combinations: all` to execute the following cases in one allocation:

| Order | Architecture | Halo backend |
| --- | --- | --- |
| 1 | Interaction Network | PhysicsNeMo |
| 2 | Interaction Network | P2P |
| 3 | Graph Transformer | PhysicsNeMo |
| 4 | Graph Transformer | P2P |

Submit either selection with the same command:

```bash
sbatch training_scripts/run_experiment.sbatch
```

Slurm returns one job ID. At job startup the launcher reads the YAML once. Each case gets fresh
GPU processes, the same data and training settings, and the same allocation. The next case
starts when its predecessor succeeds. A failure stops the series and returns a failed job.
The output is in `njord-<job-id>.out` in the submit directory. Look for `Run 1/4` through
`Run 4/4` to locate the cases.

The batch defaults are one node, two GPUs, four CPUs and 30 minutes for the entire job.
With `run.impl: auto`, training uses one unpartitioned model on one GPU and graph parallelism
on multiple GPUs. Use at least two GPUs to exercise the halo backends. All ranks share the
CPUs granted to the Slurm step. Each rank restores that CPU mask after the first collective
and before training or checking. The `CPU_MASK` lines record the actual CPU IDs.
[Slurm resource settings](../training_scripts/run_experiment.sbatch)

## Check distributed correctness

Use the same YAML and append `--check`. To check all four combinations, select `all` first:

```bash
sbatch training_scripts/run_experiment.sbatch --check
```

For each selected case the check takes a batch from the configured training data and compares
loss, forecast and parameter gradients with the unpartitioned version of the **same architecture**.
It reports relative errors and `OK` or `FAILED` for FP64 and FP32. For a personal copy of the YAML,
pass its path as the first script argument, for example
`sbatch training_scripts/run_experiment.sbatch my-run.yaml --check`.

## Where the components live

| Source | Role |
| --- | --- |
| [Run YAML](../training_scripts/experiments/base.yaml), [Slurm script](../training_scripts/run_experiment.sbatch), [config reader and launcher](../neural_lam/experiment_config.py), [CPU affinity](../neural_lam/cpu_affinity.py) | Select the cases, launch them in order and pass the shared CPU mask to every rank. |
| [Graph runner](../neural_lam/graph_parallel_run.py), [GraphEFM model](../neural_lam/models/graph_efm.py), [graph layers](../neural_lam/models/graph_layers/) | Construct the data module and selected architecture and execute the training or forecast loop. |
| [Partition registry](../neural_lam/graph_viewer/partition.py), [graph distribution](../neural_lam/graph_parallel.py) | Assign grid and mesh nodes to ranks and construct the local graph for each rank. |
| [Halo backends](../neural_lam/parallel_backends/) | Exchange remote sender features according to node ownership. |
| [Distributed check](../tests/graph_parallel_check.py) | Compare each distributed case against its reference model. |

## Add a partitioning strategy

**For a geometric method**, follow `LongitudeBands` or `RecursiveCoordinateBisection` in the
[partition registry](../neural_lam/graph_viewer/partition.py).

1. Subclass `Partitioner` and give the class a unique `name`. Implement `fit(xyz, weights=None)`
   to compute the partition boundaries for `self.k` ranks. The coordinates have shape `(N, 3)` and
   are unit vectors on the sphere. The training runner fits on the grid. The viewer also
   supports weighted fitting. [Example class](../neural_lam/graph_viewer/README.md#adding-your-own-partitioning-strategy)
2. Implement `assign(xyz)` to return a one-dimensional integer array in input node order.
   The runner calls it on the grid and each mesh level. Rank IDs range from zero to `k - 1`,
   and every rank must own at least one node on each level. Each process computes its own copy
   of the assignment, so the same inputs must produce identical owners on every rank.
3. Register the class in `STRATEGIES`, for example with the entry `MyStrategy.name: MyStrategy`.
   Set `parallel.partition` in the run YAML to that name. The YAML reader and runner both use
   this registry.
4. Run the local tests below. The partition tests exercise every registered strategy at several
   rank counts and check weighted balance. Then run the distributed `--check` with the new
   method, `run.combinations: all` and at least two GPUs.

```bash
python -m pytest -q tests/test_graph_viewer_partition.py tests/test_graph_parallel_experiment.py \
  tests/test_graph_transformer.py tests/test_shared_cpu_affinity.py
```

**For an externally computed partition**, such as a method using graph connectivity, the runner
can load the result directly. Save the owner arrays in a NumPy `.npz` file with keys `grid`,
`mesh_0`, `mesh_1` and so on, one array per layer. Use the exact graph, node ordering and rank
count of the run. The optional scalar `K` lets the runner check the rank count when it opens
the file. Select the file in the same run YAML:

```yaml
parallel:
  partition:
    method: owners_file
    path: /path/to/owners.npz
```

## Contributions

Maximilian Fricke added the P2P halo exchange backend, the Graph Transformer architecture, and shared CPU pooling for the GPU processes in Slurm jobs.

Lassi added the partition registry and its strategies, the graph viewer with its cost model of
per-GPU work and halo traffic, and cost-model-balanced partitions in the run YAML.
