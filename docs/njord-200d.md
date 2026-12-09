# Training and benchmarking on the 200-day Njord analysis subset

Use the `Transformer` branch and the existing Njord cluster environment. The
experiment expects the copied directory to contain `windows.json` and
`source_chunks/configs/analysis_ocean.yaml` with the four stores and the
`global_cluster_analysis` graph. Configure the data and output locations in
[the study YAML](../training_scripts/experiments/njord_200d.yaml). The manifest
path is relative to the ocean YAML. The result root supports `$USER`.

From the repository root on the cluster, first check memory and all four cases
using the production graph, width, halo exchange, validation and test paths:

```bash
sbatch --time=01:00:00 training_scripts/run_experiment.sbatch \
  training_scripts/experiments/njord_200d.yaml --window-limit 2 --epochs 1 --warmup-steps 1
```

For full training, submit:

```bash
sbatch --time=1-00:00:00 training_scripts/run_experiment.sbatch training_scripts/experiments/njord_200d.yaml
```

These are wall-time requests. Choose a limit within the course allocation.
The existing launcher runs Interaction Network and Graph Transformer with
PhysicsNeMo and P2P sequentially in one allocation of four 1080 Ti GPUs and
eight shared CPUs. Each case starts from scratch with the same seed, RCB
partition, batch size 1, AR4, gradient checkpointing and ten epochs. Hidden
widths are 64 (mesh), 32 (grid), 32 (mesh nodes) and 16 (edges), with three
decoder processor layers and one each in the encoder and prior. GPU memory
fit for this configuration should be established with the short job.

For a scaling comparison, submit the same YAML with
`--gpus=1080ti:2 --cpus-per-task=4` or `--gpus=1080ti:1 --cpus-per-task=2`
as options to `sbatch`. With one GPU the launcher runs one baseline per
architecture. With two or four GPUs it runs all four cases. Keep the other
settings and the number of training windows fixed. To run one combination
per job, set `run.combinations: single` and choose `model.architecture` and
`parallel.halo_backend` in a study YAML. This allows each case its own wall
time if the pilot indicates the full series would exceed one allocation.

### Data and evaluation

All ranks read the same batch and retain their owned grid nodes. Data stays
on disk between batches. Before training, the runner checks the manifest's
file count and byte total, split boundaries and alignment of the daily axes.
Samples must fit entirely within one block, including past/future forcing
and every target. Two input days and four forecast days yield 120 training
starts (four blocks of 30), 25 validation starts and 25 test starts.
Training order changes every epoch using a separate generator seeded
identically for all cases and ranks. Validation and test keep calendar order.
The window manifest supersedes the base YAML's `period`.

Training uses the existing GraphEFM objective. Validation evaluates a prior
forecast with a fixed random seed per batch, shared across cases and epochs.
For each lead and each observed variable, sum squared standardized errors
over valid grid nodes using the model's spatial weights, sum across ranks and
samples, then divide by the corresponding total weight. Average those MSEs
equally over variables and leads to select the best epoch. After training,
all ranks reload the best checkpoint and evaluate the test split once. Test
RMSE is reported in the original units and standardized units. The auxiliary
ice-density channel contributes to training only in this comparison.

### Outputs

Results go to `<study_dir>/job-<jobid>/<architecture>-<backend>-<ranks>r/`.
Each case has its own output directory and refuses to overwrite an earlier
case. A new Slurm submission creates a new series. An unsuccessful case stops
the series; a CUDA allocation failure after distributed initialization writes
an OOM record on the rank that reported it.

| File | Contents |
| --- | --- |
| `config.json` | Effective training settings, selected windows, sample counts, seed and ranks |
| `epochs.csv` | Training objective, validation MSE, and training epoch wall seconds including live loading |
| `best.pt` | Best epoch, validation score and model weights |
| `benchmark.json` | Synchronized step times (slowest rank), mean and median after warm-up, first-20 measured mean when available, CUDA peaks per GPU |
| `test_rmse.csv` | One row per forecast lead and physical variable at the selected checkpoint |

The training-step timer starts after batch loading and synchronization. It
includes device transfer, forward, backward, gradient synchronization and the
optimizer step. Validation, disk loading and the next batch are outside this
timer. The first five steps are warm-up. Reported forward/backward peaks
are absolute PyTorch allocator high-water marks (allocated and reserved),
maximized separately per GPU over measured training steps. Backward includes
gradient synchronization; optimizer updates are outside both phase peaks.
CPU runs have no CUDA phase readings. Timings and best weights are saved at
epoch boundaries. The older `physical_repeat_16` results used a different
grid, workload and timing protocol.

Compare the completed cases by passing the Slurm job directory:

```bash
python3 training_scripts/summarize_window_study.py /scratch/users/$USER/njord-results/200d/job-<jobid>
```

Replace `<jobid>` with the numeric job ID. Summary memory columns show the
highest allocated GiB over ranks. The full JSON retains each rank separately.
