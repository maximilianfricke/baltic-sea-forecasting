# Benchmarks (December 2026)

Training-step benchmarks of graph-parallel Njord on one node with four GTX 1080 Ti GPUs
(11 GB each). Figures and full tables are in
[`benchmark_results/report/`](../benchmark_results/report/) (`results.md` has every run,
`breakdown.md` the time breakdown); the presentation deck is
[`scaling-ml-ocean-forecasting.pdf`](scaling-ml-ocean-forecasting.pdf), with speaker notes in
[`scaling-ml-ocean-forecasting-notes.md`](scaling-ml-ocean-forecasting-notes.md). Raw results are in one folder per study under
[`benchmark_results/`](../benchmark_results/), and each study comes from a case file in
[`benchmarks/cases/`](../benchmarks/cases/) (see [Reproducing](#reproducing)).

**Setup unless stated:** the paper's layer structure (6 decoder processor layers, 1
encoder, 1 prior) and width ratios (grid and mesh nodes at half the mesh width, grid–mesh
edges at an eighth), so mesh width 256 is the paper's model. 1° data on a 3-level mesh
with the paper's mesh sizes. Batch 1, 1-step rollout, gradient checkpointing, fp32,
PhysicsNeMo halo exchange. Every case runs each strategy 3 times, shuffled and
interleaved with the other strategies. Numbers are medians of all measured steps.

## Main results

1. **Four GPUs train a model five times wider than one GPU can.** At 1°, the original
   single-GPU model fits up to mesh width 64 (7.4 GiB); four GPUs train width 320 (9.2 GiB per
   GPU), and width 384 runs out of memory. The paper's model (width 256) needs at least 3
   GPUs. At 0.25° nothing fits on one GPU, and half the paper's widths need all four.
   *Figures: `memory-1deg.png`, `memory-025.png`.*

2. **Speed-up.** On one GPU our code is 14% faster than the original model at width 64
   (713 vs 830 ms, same launcher, one model per fresh process, interleaved; job 13206) at
   the same memory (7.43 vs 7.37 GiB). From that one-GPU time, width 64 trains 1.9× faster
   on 2 GPUs, 2.3× on 3 and 2.6× on 4 with the model-optimised partition. Wider models need more GPUs, so their speed-up is measured from
   the smallest GPU count that fits: width 128 goes from 638 ms (2 GPUs) to 362 ms (4 GPUs,
   1.8×); width 256 from 919 ms (3 GPUs) to 714 ms (4 GPUs, 1.3×). *Figures: `scaling-1deg.png`,
   `scaling-025.png`.*

3. **Why small models stop scaling: communication.** At width 64 the compute per GPU halves
   with each doubling of GPUs (matrix multiplies 254 → 137 → 72 ms per step), but time in
   communication rises (busiest GPU 9 → 58 → 317 ms): on four GPUs a small model is
   communication-bound. Gradient all-reduce and optimizer step together are under 5% of
   every step; the cost is the halo exchanges. *Figures: `breakdown.png`; table:
   `breakdown.md`.*

4. **The partition matters most through load balance.** The model-optimised partition
   (`model_bands`) is faster than the old default (RCB) by more than 0.5% in 19 of 23
   configurations, by up to 24%, and 10–11% for the paper's model on 4 GPUs (714 vs 790 ms; with a 4-step rollout
   2.89 vs 3.22 s). The profile shows why: with RCB one GPU has more work and the other
   three wait for it at every halo exchange (up to 412 ms per step in communication kernels,
   against 61–85 ms on every GPU with `model_bands`). Ties (within 0.5%): width 64 on 4
   GPUs (communication-bound), P2P on 2 GPUs and the Graph Transformer at width 128 on 4
   GPUs; slower: 0.25° width 64 on 2 GPUs (RCB 1.6% faster). *Figures: `gain-over-rcb.png`, `waiting.png`.*

5. **Balanced partitions also fit bigger models.** RCB's busiest GPU needs about 10% more
   memory, so it runs out first: at width 256 on 3 GPUs and at 0.25° width 128 on 3 GPUs the
   model-optimised partitions train and RCB does not.

6. **All strategies, paper's model (1°, 4 GPUs).** `model_refined` 709 ms, `model_bands`
   714, Max's per-layer split 723, Nils's METIS on mesh 0 (unweighted) 733, Alex's per-layer
   RCB 737, RCB 790. The first four are within run-to-run variation (runs of one strategy
   differed by up to 5% in this job). At 0.25° (half width, 4 GPUs): `model_refined` 697,
   `model_bands` 698, per-layer split 704, Alex's 722, RCB 723, Nils's 737. Node-ID chunks,
   PhysicsNeMo's default, is deliberately bad and reported separately in the
   [partition study](partition-study.md) (12–18% slower). *Figures: `strategies-*.png`.*

7. **Realistic training settings.**
   - **Rollout length:** step time grows linearly (1° width 256: 714 ms for 1 step, 2.89 s
     for 4). The paper's 7-step rollout runs at 0.25° with half widths on 4 GPUs: 4.91 s per
     step, 8.9 GiB per GPU (1 step: 697 ms, 7.1 GiB; 4 steps: 2.79 s, 8.0 GiB). 7 steps
     cannot run at 1°: the 1° sample data's validation split has only 8 days.
   - **Gradient checkpointing:** with a 1-step rollout it costs a third of the time (paper
     model 714 vs 486 ms without) and saves no memory; with a 4-step rollout it is
     necessary (without it, width 128 already runs out of memory). All 1-step numbers above
     include this overhead; rankings and percentages are unaffected.
   - **Batch size:** batch 2 is about 4% cheaper per sample than two batch-1 steps (width
     128: 694 vs 2 × 362 ms) and does not fit with the paper's model on 4 GPUs.
   - **Halo exchange:** PhysicsNeMo is never slower than P2P: equal within 1% on 4 GPUs, and
     12% faster on 2 GPUs with `model_bands`.

8. **Graph Transformer.** Distributed training matches the single-GPU model for both
   architectures and both halo backends (float64 relative errors below 2e-13;
   [`benchmark_results/correctness/`](../benchmark_results/correctness/)). At the same widths
   the transformer takes less than half the time and memory of the Interaction Network
   (width 256, 4 GPUs: 316 ms and 3.6 GiB against 714 ms and 7.3 GiB): it has no per-edge
   MLPs. Partitioning matters less for it (`model_bands` 3% faster than RCB at width 256,
   all strategies tie at width 128), and at width 128 it gains little from 2 to 4 GPUs (303 →
   282 ms). This compares speed only, not forecast quality. *Figure: `architectures.png`.*
   These numbers are for the earlier attention-only transformer; the full mesh Transformer
   now on `main` is re-measured below.

9. **The benchmark harness agrees with the documented launcher.** The default run through
   `training_scripts/run_experiment.sbatch` with timing switched on gives 2,738 ms per step;
   the harness measured 2,733–2,913 ms for the same setting (3 runs). The difference is within
   the run-to-run variation on the node.

## Confidence intervals

The presentation's numbers come from repeated runs analysed following Hoefler and Belli,
*Scientific Benchmarking of Parallel Computing Systems* (SC 2015). The independent unit is a
run: one round of an interleaved sweep (all strategies once, in shuffled order, in one
process), or one fresh launch. A run's value is the median of its timed steps (at 1°: 8 after 3
warm-up steps; at 0.25°: 5 after 2). Per configuration we report the mean with a 95% t-interval and check
normality with Shapiro–Wilk. Ratios are ratios of mean step times with a 95% percentile
bootstrap (20,000 resamples), paired by round when the configurations were interleaved.
Rounds from several jobs are pooled and stay paired within their own round.

| Measurement | Result (mean, 95% CI) | Jobs |
| --- | --- | --- |
| Strategies, paper's model, 1°, 4 GPUs (20 rounds) | `model_bands` 708 ms; vs it: `model_refined` +0.2% (−0.2, +0.6), `per_layer_geo_rcb` +0.7% (+0.2, +1.1), `per_layer_rcb` +1.6% (+1.1, +2.2), `mesh0_metis_unweighted` +2.2% (+1.8, +2.6), `rcb` +10.4% (+9.8, +11.0) | 15800, 15837 |
| Strategies, 0.25°, width 128, 4 GPUs (20 rounds) | `model_bands` 693 ms; vs it: `model_refined` +0.3% (−0.0, +0.6), `per_layer_geo_rcb` +0.5% (+0.1, +1.0), `rcb` +2.2% (+1.8, +2.4), `per_layer_rcb` +3.5% (+3.1, +3.8), `mesh0_metis_unweighted` +3.7% (+3.7, +3.8) | 15830, 15876 |
| Profile, paper's model, 4 GPUs (10 rounds × 5 steps) | compute per GPU `rcb` 722 / 668 / 665 / 559 ms, `model_bands` 654 / 651 / 657 / 655 ms; communication `rcb` up to 383 ms; every CI within ±4.6 ms | 15827 |
| Halo backends, paper's model, 4 GPUs (10 rounds) | PhysicsNeMo 705.5 ms, point-to-point 727.5 ms, +3.1% (+2.9, +3.3) | 15809 |
| One GPU, width 64 (10 fresh launches each) | original 834 ms, ours 717 ms; original takes 1.163× as long (1.162, 1.164) | 15828 |
| Scaling, width 64, `model_bands` | 2 GPUs 375 ms (1.91× over one GPU; 5 fresh launches), 3 GPUs 315 ms (2.28×), 4 GPUs 278 ms (2.58×) (10 rounds in one process; 2 GPUs in one process is unusable: first round 379 ms, the rest 452 ms) | 15877, 15803 |
| Scaling, width 128, `model_bands` (5 fresh launches each) | 2 GPUs 625 ms, 3 GPUs 476 ms (1.31×, CI 1.31–1.32), 4 GPUs 367 ms (1.71×, CI 1.70–1.71) | 15865 |
| Scaling, width 256, `model_bands` (fresh launches) | 3 GPUs 938 ms, 4 GPUs 702 ms (1.34×, CI 1.33–1.34); repeated on another node: 932 and 703.5 ms (1.33×). 99–100% of the ideal 1.33×, not explained: no allocator retries at 3 GPUs (10.3 GiB reserved of 11), WAVES balanced to 0.1% at both counts; the step-time model, fitted only at 4 GPUs, predicts 97% | 15885, 15889 |
| Rollout, 0.25°, width 128, `model_refined` (10 rounds) | 1 step 0.69 s, 4 steps 2.79 s, 7 steps 4.89 s; peak 7.1 / 8.0 / 8.9 GiB | 15803 |
| Graph Transformer (full mesh Transformer, `main` a504061), paper's widths, 4 GPUs (10 rounds) | `model_bands` 441 ms, 5.0 GiB; Interaction Network takes 1.61× as long (1.60, 1.62); `rcb` +3.0% (+2.8, +3.3) | 15864 |

Notes:
- The two 1° strategy jobs differ by about 2% for every strategy (job-to-job drift). This
  widens the per-strategy intervals and fails the normality check for three of them, but
  cancels in the paired ratios.
- In the first 0.25° job the first round is up to 3% slower for some strategies; with both jobs
  pooled, three of the six configurations fail the normality check. The rollout cases show the same first-round
  effect (about 2%).
- Fresh launches on one GPU are nearly deterministic (±0.1 ms for our code).

## Caveats

- **Run-to-run variation.** In some jobs, later rounds ran up to 5% slower than the first
  for every strategy (activity or temperature on the node). Interleaving spreads this
  evenly across strategies, so rankings are robust, but differences below about 2% are not.
  One run of `model_bands` at 0.25°, width 64, 3 GPUs was 80 ms faster than its other two;
  that bar is marked in `gain-over-rcb.png`.
- **Not the paper's exact training.** fp32 instead of bf16 (the 1080 Ti has no fast bf16),
  1° data for the full model, mostly 1-step rollouts.
- **The earlier 0.25° ranking did not replicate.** An earlier job (10331) had `model_bands`
  8 ms behind `model_refined` at 0.25°; with shuffled order they tie (698 vs 697 ms).
  `model_refined` stays the 0.25° default, but as tied for fastest, not as the clear winner.
- **On one GPU, models rebuilt inside one sweep process run ~15% slower** than the first
  model of the process (about 850 vs 720 ms at width 64), with identical losses and steady
  GPU clocks (jobs 13197, 13206). Fresh processes, as in real training, get the fast time,
  so the one-GPU reference comes from the launcher (job 13206). The earlier "above linear"
  2-GPU speed-up (2.2×) came from using a slow in-process one-GPU time; the cause of the
  slowdown is not known.

## Reproducing

Every study is one case file run by [`benchmarks/matrix.sbatch`](../benchmarks/matrix.sbatch)
from the repository root (see its header for the case format):

| Study | Command | GPU time |
| --- | --- | --- |
| Scaling at 1° | `CASES=benchmarks/cases/scaling-1deg.txt sbatch benchmarks/matrix.sbatch` | 31 min |
| One-GPU reference | `CASES=benchmarks/cases/scaling-1gpu.txt sbatch --account=dphpc --gpus=1080ti:1 --cpus-per-task=2 --mem=24G benchmarks/matrix.sbatch` | 12 min |
| Scaling at 0.25° and capacity | `CASES="benchmarks/cases/scaling-025.txt benchmarks/cases/capacity.txt" sbatch benchmarks/matrix.sbatch` | 37 min |
| Training settings | `CASES="benchmarks/cases/settings-1deg.txt benchmarks/cases/settings-extra.txt" sbatch benchmarks/matrix.sbatch` | 55 min |
| Time breakdown | `CASES=benchmarks/cases/breakdown.txt SWEEP_ARGS="--phases --profile-steps 5" sbatch benchmarks/matrix.sbatch` (and `breakdown-w64.txt`, `breakdown-1gpu.txt` on 1 GPU) | 17 min |
| One-GPU launcher check | `CASES=benchmarks/cases/diag-launcher.txt GPU_LOG=1 sbatch --account=dphpc --gpus=1080ti:1 --cpus-per-task=2 benchmarks/matrix.sbatch` | 7 min |
| Graph Transformer | `CASES=benchmarks/cases/transformer.txt SWEEP_ARGS="--architecture graph_transformer" sbatch benchmarks/matrix.sbatch` | 8 min |
| Strategies with CIs, 1° | `CASES=benchmarks/cases/ci-1deg.txt REPS=10 sbatch benchmarks/matrix.sbatch` (run twice) | 11 min each |
| Strategies with CIs, 0.25° | `CASES=benchmarks/cases/ci-025.txt REPS=10 sbatch benchmarks/matrix.sbatch` (run twice) | 14 min each |
| 2-GPU scaling point, fresh launches | `CASES=benchmarks/cases/ci-scaling-w64-2gpu.txt GPU_LOG=1 sbatch --gpus=1080ti:2 --cpus-per-task=4 --mem=32G benchmarks/matrix.sbatch` | 6 min |
| Profile with CIs | `CASES=benchmarks/cases/ci-profile.txt REPS=10 SWEEP_ARGS="--profile-steps 5 --profile-all-rounds" sbatch benchmarks/matrix.sbatch` | 14 min |
| Halo backends with CIs | `CASES=benchmarks/cases/ci-backends.txt REPS=10 sbatch benchmarks/matrix.sbatch` | 5 min |
| Scaling and rollout with CIs | `CASES=benchmarks/cases/ci-extra.txt REPS=10 sbatch benchmarks/matrix.sbatch` | 34 min |
| One GPU with CIs | `CASES=benchmarks/cases/ci-1gpu.txt GPU_LOG=1 sbatch --account=dphpc --gpus=1080ti:1 --cpus-per-task=2 benchmarks/matrix.sbatch` | 19 min |
| Graph Transformer with CIs | `CASES=benchmarks/cases/ci-transformer.txt REPS=10 SWEEP_ARGS="--architecture graph_transformer" sbatch benchmarks/matrix.sbatch` | 4 min |
| Scaling at width 128, fresh launches | `CASES=benchmarks/cases/ci-scaling-w128.txt GPU_LOG=1 sbatch benchmarks/matrix.sbatch` | 19 min |
| Scaling at width 256, fresh launches | `CASES=benchmarks/cases/ci-scaling-w256.txt GPU_LOG=1 sbatch benchmarks/matrix.sbatch` | 14 min |

Then `python -m benchmarks.report benchmark_results/report benchmark_results/<study> ...`
rebuilds the tables and figures, and `python -m benchmarks.presentation OUT_DIR` the slides
(4K PNG and SVG in `OUT_DIR`) and the PDF deck. The data paths default to `/scratch/users/$USER/njord-data`
(1°) and `/scratch/users/$USER/njord-data-025/configs` (0.25°, the 30-day benchmark
subset); set `DATA1` and `DATA025` to override.
