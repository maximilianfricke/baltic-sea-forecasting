# Partition study: which split of the graph trains fastest?

Measurements on GTX 1080 Ti GPUs (one node, at most 4 GPUs). The first section uses the
paper's model (December 2026), the second the smaller model of the earlier runs, rerun on
`main` (December 2026); the sections after it are the original study (November 2026), whose
raw results, job scripts, partition files and figure scripts are on the branch
[`archive/partition-study-2026-11-30`][archive], in
[`benchmark_results/partition-comparison/`][results] (see its README for every job) and
[`benchmarks/partition_candidates/`][scripts].

## The paper's model (December 2026)

Results, summaries and figures in
[`benchmark_results/partitioning/paper-model-1deg-paper-mesh/`](../benchmark_results/partitioning/paper-model-1deg-paper-mesh/)
and
[`benchmark_results/partitioning/paper-layers-half-width-025/`](../benchmark_results/partitioning/paper-layers-half-width-025/);
job script `benchmarks/partitioning/paper_sweep.sbatch`.

**How close we can get.** Main builds the paper's architecture exactly: the published
checkpoint (22.0 M parameters: 6 decoder processor layers, 1 encoder, 1 prior; hidden 256,
grid and mesh nodes 128, grid–mesh edges 32) loads strictly (job 10311). It does not fit
on our GPUs at the paper's 0.25° resolution: the paper trains in bf16-mixed precision, and the
1080 Ti has no fast bf16, so we train in fp32. Even split over 4 GPUs with gradient
checkpointing, every width we tried runs out of 11 GB, down to mesh width 128 (jobs 10311,
10318), because the grid side dominates memory. Two configurations do fit, and we measured
both:

- **Exact paper model at 1°** on a cluster mesh built to the paper's sizes (33,772 / 8,390 /
  2,076 nodes against the paper's 33,777 / 8,409 / 2,088): 8.1 GiB per GPU. Everything but
  the input grid matches the paper.
- **Paper layer counts at half width at 0.25°** on the paper's own graph (hidden 128, grid
  and mesh 64, edges 16): 7.0 GiB per GPU.

Training step, batch 1, one AR step, gradient checkpointing, 4 GPUs, PhysicsNeMo halo
exchange; all strategies interleaved, 3 runs each (39 and 25 measured steps per run); 20th
percentile of all steps. The cost model is
[`paper_model_cluster_3level.json`](../neural_lam/graph_viewer/weights/paper_model_cluster_3level.json),
with work per edge and per node weighted by measured multiply-adds (grid–mesh edges cost 0.20
of a mesh edge in this model).

| Configuration | Default `rcb` | `lon_bands` + cost model | `rcb` + cost model | `model_bands` | `model_refined` | Job |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Paper model, 1° | 748.9 ms (median 772.0) | 701.6 ms | 699.6 ms | **695.5 ms** | 698.7 ms | 10330 |
| Paper layers, half width, 0.25° | 710.0 ms | 701.1 ms | – | 705.0 ms | **696.3 ms** | 10331 |

**With the paper's model, main's default is 8% slower than the best split at 1°** (11% by
median), more than with the 2-layer model (2–5%, below). RCB on node coordinates leaves the
busiest GPU 10% more work than an even split; every strategy that balances the cost model's
work is within 1% of the best. METIS, Mt-KaHyPar and RCB on the finest mesh are 6–10% slower
than the best, and node-ID chunks 18%. Peak memory follows the imbalance: 7.35 GiB for the
balanced strategies, 8.07 GiB for `rcb`.

**At 0.25° the partition matters less:** the step is 64% fixed cost (446 ms of 700), and the
balanced strategies are within 1.3% of each other (696–705 ms; the per-layer split and plain
longitude bands are among them). `rcb` is 2% slower, METIS on mesh 0 4% and chunks 12%.
Here `model_refined` is the fastest, unlike with the 2-layer model at 0.25°.

**The step-time model fits the paper's model better than the 2-layer one.** At 1°, over the
11 strategies and 7 synthetic partitions:

time = 69.8 ms + 0.579 µs × span + 0.252 µs × traffic (R² = 0.984, RMS error 5.0 ms)

and at 0.25° (8 strategies): 446.0 ms + 0.182 µs × span + 0.093 µs × traffic (R² 0.963). The
traffic-to-span ratio, the only part that shapes a partition, is 0.44 and 0.51, against the
0.66 the strategies optimised for. Under the new fits `model_bands` and `model_refined` are
within 1.8 ms (1°) and 2.5 ms (0.25°) of the model's floor (perfect balance and the smallest
halo of any strategy), so re-optimising cannot gain more than the run-to-run noise, and the
runs were not repeated. The cost model now carries the 1° fit.

## Rerun on main, 2-layer model (December 2026)

Job scripts, analysis and figure code are in
[`benchmarks/partitioning/`](../benchmarks/partitioning/); results, summaries and figures in
[`benchmark_results/partitioning/2-layer-uniform-width/`](../benchmark_results/partitioning/2-layer-uniform-width/). Training step, batch 2
(0.25°: batch 1), one AR step, `processor_layers 2`, no gradient checkpointing, PhysicsNeMo
halo exchange unless stated. Every job runs all strategies interleaved, 2–4 times, 15–45
measured steps each.

> **Model configuration.** To stay comparable with the November study, every run uses 2
> decoder processor layers (1 encoder, 1 prior) and one width for all hidden representations.
> Main's default model has 3 decoder layers, and the paper's model is deeper and narrower at
> the grid (6 processing layers; mesh 256, grid 128, grid–mesh edges 32). More layers shift
> work towards the mesh, and narrower grid–mesh edges make grid edges cheaper than the
> step-time model assumed (it counted every edge update alike). The paper's model is measured
> [above](#the-papers-model-december-2026).

**Main's default (`rcb`) is 2–5% slower than the best split** at hidden ≥ 128 on the 1°
graphs. `model_bands`, which minimises the step-time model below, is the fastest or tied for
fastest everywhere, including 0.25°; `model_refined` is slightly faster still at 1° but slower
at 0.25°:

| Configuration | Default `rcb` | `lon_bands` + cost model | `model_bands` | `model_refined` | Job |
| --- | ---: | ---: | ---: | ---: | --- |
| 1° icosahedral, hidden 256, 4 GPUs | 200.6 ms | 193.0 ms | 191.2 ms | **191.0 ms** | 10150 |
| same, P2P halo exchange | 198.9 ms | 194.0 ms | 192.5 ms | **191.2 ms** | 10155 |
| same, 2 GPUs | 367.5 ms | 361.3 ms | 361.6 ms | 358.8 ms (`lon_bands`: 357.9) | 10154 |
| 1° icosahedral, hidden 128, 4 GPUs | 102.6 ms | 100.0 ms | 100.1 ms | **99.5 ms** | 10169 |
| 1° icosahedral, hidden 64, 4 GPUs | 83.1 ms | 80.4 ms | 82.5 ms | 83.1 ms | 10168 |
| 1° cluster graph, hidden 256, 4 GPUs | 215.2 ms | 209.2 ms | 208.7 ms | **207.9 ms** | 10153 |
| 0.25° cluster graph, hidden 64, 4 GPUs ¹ | 338.9 ms | 341.4 ms | **333.9 ms** | 355.0 ms | 10201 |

¹ 20th percentile of 111 steps per strategy (3 runs of 37): bursts of interference on the
node added 30–100 ms to stretches of some runs, and the clean steps are tight (± 2 ms). By
median the order is the same (`model_bands` 335.7, `rcb` 347.6 ms). An earlier, shorter job
(10161; 2 runs of 15 steps) also had `model_bands` fastest (324.3 ms mean, `rcb` 338.2 ms).

Full tables, with every strategy, in
[`configs.md`](../benchmark_results/partitioning/2-layer-uniform-width/configs.md).

- At hidden 64 all strategies are within run-to-run noise (spreads up to 12 ms): the step is
  dominated by fixed costs, and even node-ID chunks is not slower.
- METIS, Mt-KaHyPar and RCB on mesh 0 are no faster than the default; node-ID chunks is 4–15%
  slower wherever the partition matters.
- `model_refined` gains over `model_bands` on 1° graphs but is 5% slower than the default at
  0.25°, about 20 ms above its prediction: at that size its scattered single-node moves cost
  more than the model's traffic term captures. Use `model_bands` there. Both take longer to
  compute than the other strategies: 2 s and 5 s per rank at 1°, 40 s and 65 s at 0.25°.
- Peak memory differs by at most 7% between strategies (1° hidden 256: 2.98 GiB for
  `model_refined` to 3.18 GiB for `rcb`).

**The step-time model holds on main.** Fitted on the eleven strategies of job 10150:

time = 49.6 ms + 0.76 µs × span + 0.35 µs × traffic (R² = 0.972, RMS error 1.2 ms)

with span and traffic as defined [below](#a-model-of-step-time). Other configurations give
R² 0.93–0.99 (P2P 0.992, cluster graph 0.987, hidden 128 0.969, 2 GPUs 0.929); at hidden
64 the partition explains nothing (R² 0.14).

**At 0.25°** (job 10201) the fit uses the eight strategies plus seven synthetic partitions
(cost-balanced bands with random node moves or shifted borders, as in November):
time = 38.0 ms + 0.147 µs × span + 0.098 µs × traffic (R² 0.89 on the 20th percentiles,
0.80 on means). The ratio of the traffic and span coefficients, the only part that changes a
partition, is 0.67, against 0.66 in the November fit the strategies used so far. Recomputed
with the 0.25° coefficients, `model_bands` gives exactly the same split and `model_refined`
moves 0.9% of the grid nodes for a modelled 0.1 ms (job 10220), so the 0.25° results above
did not suffer from 1° coefficients and needed no rerun. The 0.25° cost model now carries
this fit. Under the main fit, `model_refined` is 0.7 ms above the model's floor
(perfect balance and minimal halo), and re-optimising with the main coefficients instead of
the November ones gains 0.02 ms: further gains need a better model, not a better search.
Counting one halo exchange per grid-to-mesh application (main's backends) instead of the
measured two does not improve the fit (R² 0.971).

**Chunked inference on main** (0.25° `global_cluster_analysis`, batch 1, forecast step,
jobs 10140, 10142, 10161): unchunked, one GPU runs out of memory at hidden 112. With
`run.inference_chunk_rows: 65536` it forecasts hidden 256 at 8.75 GiB and 1.71 s per step
(16384 rows: 8.61 GiB, 1.66 s). At hidden 64 chunking costs 4% (687 vs 661 ms) and halves
peak memory (2.70 vs 5.38 GiB). Split over 4 GPUs, chunked, hidden 256 takes 0.60 s per
step (median) at 2.59 GiB per GPU.

## Original study (November 2026)

> **Code version.** All GPU runs in this and the following sections used the model-parallel
> implementation of the `message-passing` branch (now
> [`archive/message-passing-2026-11-26`][mp]), not the PhysicsNeMo/P2P runner on `main`.
> The ranking carried over to `main` (above); the coefficients did not.

### Six strategies on 4 GPUs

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

### A model of step time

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

### Scaling and memory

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

### Reproducing on `main`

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
