# P2P message passing on global-model

The original model and training code come from **global-model@76b30d7**.
The P2P adapter partitions the graph and exchanges features across ranks.

The previous experiments remain on `archive/message-passing-2026-11-26`.
The superseded rebuild with CPU assignment is saved by the tag
`archive/message-passing-with-affinity-2026-11-26`.

## What is added

- `partition.py`: accept node owners, assign each edge to its receiver, and
  construct unique remote-sender lists while retaining original edge order.
- `transport.py`: our `torch.distributed` P2P sends/receives and reverse-gradient
  accumulation. No PhysicsNeMo dependency or comparison machinery.
- `model.py`: wrap the original GNN layers. Their MLPs, aggregation, encoders,
  decoder, prior/posterior, loss, AR feedback and checkpoint implementation
  remain the original code. Globally indexed latent noise preserves the
  reference samples; shared parameter gradients are summed across ranks.
- `data.py`: live Zarr input through the original WeatherDataset, with a
  reproducible sample order shared by all ranks.
- `validation.py`: compare predictions, loss, gradients, two complete unmasked
  AdamW updates and prior-only inference directly against the original model.
- `run.py`: one P2P run, raw per-rank observations and phase timings.

The geographic split is a development default; `--owners` accepts an external
ownership file. The final partitioning is the other team members' work.

## CPU placement

Slurm and torchrun supply inherited CPU placement by default. Job 6719
reproduced the four-GPU restriction to the same two CPUs across all ranks.
Set `MP_CPU_POLICY=disjoint` to run in a Slurm step using the job's existing
allocation and split the verified CPU mask evenly across ranks. On four GPUs
with eight allocated CPUs, each rank gets a disjoint pair. The runner restores
the assignment before loading batches and verifies it at measurement
boundaries. The result records the assigned and observed masks for every rank.

To compare CPU placement against job 6719 with identical live loader settings:

```bash
MP_CPU_POLICY=disjoint MP_HIDDEN_DIM=64 MP_DATA_MODE=shards MP_WORKERS=8 \
  bash jobs/submit_message_passing.sh 4 full
```

## Data input

- `MP_DATA_MODE=shards` (cluster default) opens the existing
  `partitioned/physical_repeat_16/geographic_rcb_ws{1,2,4}/rank_N` ocean and
  atmosphere stores. The loader checks their grid IDs against model ownership
  and their timestamps and splits against the source stores. A custom grid
  ownership file requires shards with those same grid IDs.
- `MP_DATA_MODE=original` reads each batch from the original full stores on
  every rank and selects the owned points before copying to the GPU.

Both modes use the same input windows, seeded sample order and global
normalization statistics. A reference batch from the full stores verifies
the rank-local tensors and model before timing starts. The Slurm job stages
the original dataset and, in shards mode, the selected GPU layout from
scratch into a single job directory under the node's `$TMPDIR`. Each rank
reads its input from that directory. Copy time is recorded separately in
`staging.txt` beside the benchmark result. The cluster default is one
worker per rank with prefetch 2. Set `MP_WORKERS` to change the worker
count. Workers use spawn and remain active throughout the run.

## Model and measurements

H64 for grid/mesh/edges/latents, decoder L2, prior/posterior L1, global batch 2,
AR4, FP32, WMSE+KL and checkpointing. Optimizer: AdamW .001, betas .9/.95,
weight decay .1. Original deterministic and Normal-validation policies stay on.
On one GPU all graph nodes are local and the P2P transport returns them directly.

`data_read_ms` is the exposed DataLoader wait, not all background worker work.
`partition_select_ms` measures selection of owned points; `host_to_device_ms`
measures copying and completion; `rank_wait_ms` measures readiness waiting.
The model interval includes forward/backward halo communication, original
checkpoint replay, parameter-gradient synchronization, optimizer and loss
reduction. Model phase sums use the same critical rank per step; application
throughput uses the maximum rank end-to-end interval. Every rank's raw records
and CPU observations are retained. A slow run is still recorded for diagnosis.

## Verify locally

```bash
MPLCONFIGDIR=/private/tmp/njord-matplotlib-cache MLFLOW_DISABLE_AGENT_HINT=1 \
  .venv/bin/python -m pytest --noconftest -q tests/test_message_passing.py
```

The isolated suite avoids legacy fixtures for a removed datastore. It tests
P2P on 1/2/4 Gloo ranks, checkpoint on/off, unequal and send-only halo traffic,
and agreement between the local H64 original data and each set of shards.

## Cluster comparison

Run the two full jobs one at a time after checking the shard smoke result.

```bash
MP_DATA_MODE=shards MP_WORKERS=1 bash jobs/submit_message_passing.sh 2 smoke
MP_DATA_MODE=original MP_WORKERS=1 bash jobs/submit_message_passing.sh 2 full
MP_DATA_MODE=shards MP_WORKERS=1 bash jobs/submit_message_passing.sh 2 full
```

Full jobs use 10 warmup and 50 measured steps. Smoke uses one measured step.
Each run writes `benchmark_results/message-passing/PHASE-Kgpu-JOB/result.json`
with input mode, loader settings and CPU snapshots for every rank.

For strong scaling, use shards at the same hidden size on 1, 2 and 4 GPUs.
The default is H64. For H128, set `MP_HIDDEN_DIM=128` on each submission.
The result JSON records the selected width under `model_args.hidden_dim`.
