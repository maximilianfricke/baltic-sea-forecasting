# Partition study: which split of the graph trains fastest?

Measurements on GTX 1080 Ti GPUs (one node, at most 4 GPUs), November 2026. Raw results, job
scripts, partition files and figure scripts are on the branch
[`archive/partition-study-2026-11-30`][archive], in
[`benchmark_results/partition-comparison/`][results] (see its README for every job) and
[`benchmarks/partition_candidates/`][scripts].

> **Code version.** All GPU runs used the model-parallel implementation of the
> `message-passing` branch (now [`archive/message-passing-2026-11-26`][mp]), not the
> PhysicsNeMo/P2P runner on `main`. The method and the ranking should carry over; the
> fitted coefficients below belong to that implementation and need a rerun on `main`
> before they are quoted for it.

## Six strategies on 4 GPUs

`global_hierarchical_graph` (1°, 42,348 grid nodes, mesh levels of 7,193 and 1,812 nodes),
GraphEFM with hidden size 256, batch 2, one AR step, 5 warm-up and 25 measured steps per run,
7–10 runs per strategy over jobs 6088, 6104 and 6116.

| Strategy | Name on `main` | Step time (mean) | Peak memory per GPU |
| --- | --- | ---: | ---: |
| Per-layer split | `per_layer_geo_rcb` | 244.3 ms | 4.60 GiB |
| Longitude bands | `lon_bands` with a cost model | 244.9 ms | 4.58 GiB |
| METIS on mesh 0 | `mesh0_metis` | 248.8 ms | 4.73 GiB |
| Mt-KaHyPar on mesh 0 | `mesh0_mtkahypar` | 251.4 ms | 4.78 GiB |
| RCB on mesh 0 | `mesh0_rcb` | 252.6 ms | 4.76 GiB |
| Node-ID chunks | `chunks` | 278.2 ms | 4.65 GiB |

- Longitude bands and the per-layer split are tied for fastest and use the least memory.
- The partitioners that minimise communication (METIS, Mt-KaHyPar) are 1.5–3% slower: they
  send the least halo data but leave one GPU with more work.
- Chunks is about 14% slower. It balances work but sends about 70 MB of halo per step and
  sample, 20–70 times more than the others.
- `lon_bands` with `neural_lam/graph_viewer/weights/global_hierarchical_graph_h256.json`,
  `per_layer_geo_rcb`, `mesh0_rcb` and `chunks` reproduce the measured owner files node for
  node. METIS and Mt-KaHyPar results depend on platform and threads; to rerun the measured
  partitions, load their owner files (`partitions_hier/` on the archive branch) with
  `method: owners_file`.

## A model of step time

Two quantities from the [graph viewer's cost model](../neural_lam/graph_viewer/README.md),
both computed from the partition alone:

- **span**: the work on the critical path,
  span = Σ over layers of passes(layer) × max over GPUs of work(gpu, layer),
  with work = #edges + 0.75 × #nodes that a GPU updates in that layer, and passes = how often
  a training step evaluates the layer.
- **traffic**: the halo node copies received by the busiest GPU per step,
  max over GPUs of Σ over layers of exchanges(layer) × halo(gpu, layer).

Fitted to the six strategies:

time = 106.0 ms + 0.73 µs × span + 0.49 µs × traffic (R² = 0.993, RMS error 1.0 ms)

**Does it predict partitions it has not seen?** Eight synthetic partitions (job 6133) vary
balance and communication independently: longitude bands with 1–30% of nodes reassigned at
random, borders shifted so one GPU gets 10% or 20% more work, both, and a fully random split.

- Fitted on the eight synthetic partitions, the model predicts the six real strategies with
  R² = 0.89 (RMS error 3.8 ms). Five of six are within 2.6 ms; chunks runs 8.6 ms faster than
  predicted.
- Fitted on the six real strategies, it predicts the synthetic ones with R² = 0.90; all eight
  run slower than predicted, most of all far outside the fitted range.
- Controlled families give 0.91 µs per edge update of span and 0.62 µs per node copy of
  scattered halo. Chunks' contiguous halo costs about 0.49 µs per copy, which is why one
  linear traffic term cannot fit both.

At this scale a partition is fast if it keeps span low. Halo traffic matters only when it
reaches tens of MB per step.

## Scaling and memory

Training on `global_cluster_graph` (1°), per-layer split, batch 2 (job 5882); inference on
the 0.25° `global_cluster_analysis` graph, batch 1 (jobs 5932, 5956):

- **Training, 1 → 4 GPUs at hidden 128:** 360 → 149 ms per model step (2.4× faster) and
  6.85 → 2.55 GiB peak per GPU.
- **Largest hidden size in training:** 496 on 4 GPUs (9.56 GiB) and 320 on 2 GPUs (measured);
  about 190 on 1 GPU (extrapolated from the hidden 64 and 128 peaks).
- **Inference at 0.25°:** unchunked, one GPU fits hidden 112 and runs out of memory at 128. With
  `run.inference_chunk_rows: 65536` it forecasts with hidden 256 (8.59 GiB, 1.51 s per step);
  split over 4 GPUs a step takes 0.40 s (5.33 GiB per GPU). Chunking handles memory; splitting
  handles latency.

## Reproducing on `main`

1. Select each strategy in the run YAML (see
   [Choose a partition](graph-experiments.md#choose-a-partition)), or load the archived owner
   files with `method: owners_file`.
2. Run one 4-GPU job per strategy with the settings above and compare step times.
3. Recompute span and traffic with the graph viewer and refit the three coefficients.
   Recheck the exchanges per layer in the cost model first: `main`'s halo backends exchange
   in every graph-layer call.

[archive]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30
[results]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30/benchmark_results/partition-comparison
[scripts]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30/benchmarks/partition_candidates
[mp]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/message-passing-2026-11-26
