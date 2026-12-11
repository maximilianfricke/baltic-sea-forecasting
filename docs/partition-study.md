# Partition study: which split of the graph trains fastest?

Measurements on GTX 1080 Ti GPUs (one node, at most 4 GPUs). The baseline is the paper's
model; earlier studies with a smaller model are summarised [at the end](#earlier-studies) and
kept on archive branches.

**Short answer:** with a cost model that matches the graph and the model, use `model_bands`
at 1° and `model_refined` at 0.25° (the defaults; at 0.25° the two tie). With the paper's
model at 1°, `model_bands` trains 8–11% faster than main's old default (`rcb`). Scaling,
memory and training-setting benchmarks are in [benchmarks](benchmarks.md).

## Baseline: the paper's model (December 2026)

Results, summaries and figures in
[`benchmark_results/partitioning/paper-model-1deg-paper-mesh/`](../benchmark_results/partitioning/paper-model-1deg-paper-mesh/)
and
[`benchmark_results/partitioning/paper-layers-half-width-025/`](../benchmark_results/partitioning/paper-layers-half-width-025/);
job script [`benchmarks/partitioning/sweep.sbatch`](../benchmarks/partitioning/sweep.sbatch).
The checks below (checkpoint load, memory) are in
[`benchmark_results/partitioning/paper-feasibility/`](../benchmark_results/partitioning/paper-feasibility/).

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
median), more than with the 2-layer model of the earlier runs (2–5%). RCB on node coordinates leaves the
busiest GPU 10% more work than an even split; every strategy that balances the cost model's
work is within 1% of the best. METIS, Mt-KaHyPar and RCB on the finest mesh are 6–10% slower
than the best, and node-ID chunks 18%. Peak memory follows the imbalance: 7.35 GiB for the
balanced strategies, 8.07 GiB for `rcb`.

**At 0.25° the partition matters less:** the step is 64% fixed cost (446 ms of 700), and the
balanced strategies are within 1.3% of each other (696–705 ms; the per-layer split and plain
longitude bands are among them). `rcb` is 2% slower, METIS on mesh 0 4% and chunks 12%.
Here `model_refined` is the fastest, unlike with the 2-layer model of the earlier runs, and
`model_bands` is fifth: 8 ms (1.1%) behind in every run and 7 ms slower than modelled, so
something the step-time model does not capture costs it time at 0.25° (not investigated).
The strategies optimised for the November ratio (0.66), not this fit's 0.51, but that is not
the cause: recomputed with the 0.25° fit (job 11349), `model_bands` moves 134 of 719,493
nodes for no modelled change (698.3 ms) and `model_refined` moves 1.6% of grid nodes for
0.4 ms. The 0.25° fit is in `paper_model_cluster_3level_025.json`, which the run script uses
at 0.25°.
`model_refined` was therefore made the default at 0.25°. **A later rerun with the strategy
order shuffled every round (December, [benchmarks](benchmarks.md)) did not reproduce the
gap:** `model_refined` 697 ms, `model_bands` 698, per-layer split 704, `rcb` 723. At 0.25°
the two model strategies tie; the earlier gap was at least partly an ordering effect.

**The step-time model fits the paper's model better than the 2-layer one.** At 1°, over the
11 strategies and 7 synthetic partitions:

time = 69.8 ms + 0.579 µs × span + 0.252 µs × traffic (R² = 0.984, RMS error 5.0 ms)

with span and traffic as defined [below](#the-step-time-model)

and at 0.25° (8 strategies): 446.0 ms + 0.182 µs × span + 0.093 µs × traffic (R² 0.963). The
traffic-to-span ratio, the only part that shapes a partition, is 0.44 and 0.51, against the
0.66 the strategies optimised for. Under the new fits `model_bands` and `model_refined` are
within 1.8 ms (1°) and 2.5 ms (0.25°) of the model's floor (perfect balance and the smallest
halo of any strategy), so re-optimising cannot gain more than the run-to-run noise, and the
runs were not repeated. The cost model now carries the 1° fit.

### Reproducing the baseline

From the repository root on the cluster:

```bash
sbatch benchmarks/partitioning/sweep.sbatch             # 1°, exact paper model (job 10330)
CASE=025 sbatch benchmarks/partitioning/sweep.sbatch    # 0.25°, half widths (job 10331)
```

The job builds the paper-sized 1° mesh on first use, runs every strategy three times
interleaved (`STRATEGIES` and `REPS` override this), then writes the summary with the fit and
the slide figures next to the raw results, in
`benchmark_results/partitioning/<configuration>/<job>/`. To compare configurations in one
table and slide, pass their summaries to `python -m benchmarks.partitioning.configs`.

## The step-time model

Two quantities from the [graph viewer's cost model](../neural_lam/graph_viewer/README.md),
both computed from the partition alone:

- **span**: the work on the critical path,
  span = Σ over layers of passes(layer) × max over GPUs of work(gpu, layer),
  with work = e(layer) × #edges + v(layer) × #nodes that a GPU updates in that layer, and
  passes = how often a training step evaluates the layer. e and v are the multiply-adds per
  edge and per updated node, relative to a mesh edge with equal widths (1 and 0.75 when all
  widths are equal; 0.20 and 0.19 for the paper's grid–mesh layers).
- **traffic**: the halo node copies received by the busiest GPU per step,
  max over GPUs of Σ over layers of exchanges(layer) × halo(gpu, layer).

time = constant + a × span + b × traffic, fitted per configuration. Only the ratio b / a
changes which partition is best; `model_bands` and `model_refined` minimise this time for the
coefficients in their cost model.

## Earlier studies

**2-layer model on main (December 2026).** The same strategies with 2 decoder layers and
one width everywhere (the November study's model), on the 1° icosahedral and cluster graphs
at hidden 64–256, 2 and 4 GPUs, both halo backends, and 0.25° at hidden 64. `rcb` was 2–5%
slower than the best split at hidden ≥ 128; at hidden 64 all strategies were within noise.
`model_bands` was fastest or tied everywhere; `model_refined` was slightly faster at 1° but
5% slower at 0.25°. The step-time model fitted with R² 0.93–0.99. The same jobs measured
edge-chunked inference at 0.25°: with `run.inference_chunk_rows: 65536` one GPU forecasts
hidden 256 (8.75 GiB, 1.71 s per step), against running out of memory at hidden 112
unchunked. Results, tables, figures and job scripts are on
[`archive/partitioning-2-layer-2026-12`][archive2], in `benchmark_results/partitioning/2-layer-uniform-width/`
(see its README and `configs.md`) and `benchmarks/partitioning/`; that branch also has the
one-off scripts behind the checks above.

**Original study (November 2026).** Six strategies with the model-parallel implementation of
the `message-passing` branch (now [`archive/message-passing-2026-11-26`][mp]), hidden 256 on
the 1° hierarchical graph. Longitude bands and the per-layer split were tied for fastest;
METIS and Mt-KaHyPar sent the least halo but were 1.5–3% slower from imbalance; node-ID
chunks was 14% slower from 20–70 times more halo traffic. The step-time model was first fitted
there (R² 0.993) and checked on eight synthetic partitions (R² 0.89–0.90). It also measured
scaling: training at hidden 128 went from 360 to 149 ms per step from 1 to 4 GPUs. Raw
results, job scripts and partition files are on [`archive/partition-study-2026-11-30`][archive],
in [`benchmark_results/partition-comparison/`][results] and
[`benchmarks/partition_candidates/`][scripts].

[archive2]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partitioning-2-layer-2026-12
[archive]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30
[results]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30/benchmark_results/partition-comparison
[scripts]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30/benchmarks/partition_candidates
[mp]: https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/message-passing-2026-11-26
