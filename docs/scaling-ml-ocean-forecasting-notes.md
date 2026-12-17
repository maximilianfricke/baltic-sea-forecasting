# Speaker notes: Scaling ML Ocean Forecasting with Multi-GPU Parallelism

Notes for [`scaling-ml-ocean-forecasting.pdf`](scaling-ml-ocean-forecasting.pdf), one section
per slide: the point in one sentence, a fuller explanation and the exact experimental
setting. Numbers come from
[`benchmark_results/`](../benchmark_results/); [`benchmarks.md`](benchmarks.md) has the full
results and caveats.

## Standard setting (applies unless a slide says otherwise)

- **Hardware:** one node of the ETH student cluster with 4× NVIDIA GTX 1080 Ti (Pascal,
  11 GB each, no tensor cores, no fast bf16, no NVLink: the GPUs talk over PCIe). fp32.
- **Software:** PyTorch with NCCL; halo exchange through PhysicsNeMo (NVIDIA's
  distributed-graph library) unless stated.
- **Model:** Njord's GraphEFM with Interaction Network layers, in the paper's layer
  structure: decoder 6 processor layers, encoder and prior 1 each. "Hidden size 256" is the
  paper's model: mesh features 256, grid and mesh-node features 128, grid–mesh edge features
  32. Smaller "hidden sizes" scale all widths together. The paper's published checkpoint
  loads into this configuration.
- **Graph at 1°:** `global_cluster_paper_1deg`, a 3-level K-means cluster mesh with the
  paper's mesh sizes.
  - Nodes: 42,348 ocean grid nodes; mesh levels 33,772 / 8,390 / 2,076 (44,238 mesh nodes).
  - Edges: grid→mesh 59,963; mesh→grid 126,615; within mesh levels 196,964 / 48,148 /
    11,526; between levels 33,772 and 8,390 each way.
- **Graph at 0.25°:** `global_cluster_analysis`, the paper's graph, about 675k ocean grid
  nodes, on the 30-day analysis subset of the data.
- **Data at 1°:** `global_ocean_1`: 27 ocean state variables (sea-surface height, sea ice
  concentration and thickness, temperature, salinity and two velocity components at 6
  depths), 7 atmospheric forcings, day-of-year and 7 static fields. Training period
  2023-01-01 to 01-14.
- **Training step:** batch 1, 1-step rollout, gradient checkpointing.
- **Measurement** (slides 6, 13–15c, 17–22; following Hoefler and Belli, *Scientific
  Benchmarking of Parallel Computing Systems*, SC 2015):
  - A *run* is a short training job with the GPUs synchronised after every step. At 1°: 3
    warm-up steps, then 8 timed steps. At 0.25°: 2 warm-up, then 5 timed (12 in the 1-step
    rollout case of slide 19). Its value is the median of its timed steps.
  - Runs are either rounds of an interleaved sweep (every configuration once per round, in
    shuffled order, inside one process) or fresh launches (one process per run, used on 1
    and 2 GPUs, where models rebuilt inside a process run at a different speed).
  - 5–20 runs per configuration. A configuration's time is the mean over runs with a 95%
    t-interval. A comparison is a ratio of mean times with a 95% percentile bootstrap
    (20,000 resamples), paired by round when the configurations were interleaved.
  - Reported memory is PyTorch's peak allocated memory on the busiest GPU.
  - Slides 9–12 use the earlier partition study (job 10330: 3 runs per strategy, median of
    the timed steps).
- **Strategy names on the slides:**

  | Slide name | Code name | What it does | Author |
  |---|---|---|---|
  | Coordinate Bisection | `rcb` | halves the grid along its longest axis twice; mesh follows the grid | old default |
  | Equal-Load Slices | `lon_bands_cost` | longitude slices with equal modelled work, one border for all layers | us |
  | **WAVES** | `model_bands` | Equal-Load Slices, then each layer's borders moved while the predicted step time falls | us (default at 1°) |
  | WAVES + SURF | `model_refined` | WAVES, then single border nodes moved while the predicted time falls | us (default at 0.25°) |
  | Per-Layer Quadrants | `per_layer_geo_rcb` | each layer split into 4 geographic quarters on its own | Max |
  | Mesh-Anchored Graph Cut | `mesh0_metis_unweighted` | METIS on mesh level 0, other layers follow | Nils |
  | Per-Layer Bisection | `per_layer_rcb` | Coordinate Bisection on each layer separately | Alex |
  | Index Chunks | `chunks` | blocks of node numbers; PhysicsNeMo's default | deliberately bad baseline |

  WAVES: Workload-Aware slicing Via the Estimated Step-time. SURF: Single-node Updates
  Refining the Frontier.

---

## 1 · Title: "Scaling ML Ocean Forecasting with Multi-GPU Parallelism"

**In one sentence:** We split a graph-based ocean forecasting model over several GPUs, and a
cost model of the training step tells us how to split it so training is faster and every GPU
uses the same memory.

**In more detail:** The model is Njord, a graph neural network that forecasts the global
ocean. On the cluster's 11 GB GPUs it does not fit at the paper's size, so we distribute the
graph over up to 4 GPUs. The talk covers three things: how the distribution works, a model
that predicts a training step's time from the partition alone, and a partition built from
that model (WAVES). Then come the results: speed, memory, scaling and realistic training
settings.

**Setting:** none (title slide).

---

## 2 · "One GPU fits only a quarter of the paper's hidden size"

**In one sentence:** On one of our GPUs the model only fits at a quarter of the paper's
hidden size, which is why we need several GPUs.

**In more detail:** Hidden size is the number of features per mesh node; the paper uses 256.
We tried sizes in steps of 32 on one GPU. Hidden size 64 trains, using 7.4 GiB of the 11 GB,
and 96 already runs out of memory: 64 is a quarter of the paper's 256. At
0.25° nothing fits on one GPU, not even hidden size 64.

**Setting:**
- Original (unpartitioned) model on 1 GPU, paper's layer structure, all widths scaled with
  the hidden size; 1° graph and data; batch 1, 1-step rollout, gradient checkpointing.
- Hidden sizes 64, 96, 128, 160, 192, 256 tried at 1°: only 64 trains. At 0.25°, 64, 96 and
  128 all run out of memory.
- Job 13057 (`scaling-1gpu`).

---

## 3 · "Setup: the paper's model on four student GPUs"

**In one sentence:** Everything that follows runs the paper's model on one node with four
11 GB GPUs, and every measured number is a mean over repeated runs with a 95% confidence
interval.

**In more detail:** The four cards are the hardware, the model, the graph and how we
measure. The measurement card is the one to dwell on. Each configuration is run 5–20 times;
a run is the median of its timed training steps (8 after 3 warm-up at 1°, 5 after 2 at
0.25°). Comparisons between
strategies are interleaved: every round runs each strategy once in a new random order, so a
slow period on the node hits all of them, and differences are computed round by round. On 1
and 2 GPUs each run is a fresh launch instead, because models rebuilt inside one process run
at a different speed there.

**Setting:** see "Standard setting" above.
- Hardware: 4× GTX 1080 Ti, one node, fp32, PyTorch + PhysicsNeMo.
- Model: 6 decoder processor layers; hidden size 256, grid and mesh-node features 128,
  grid–mesh edge features 32.
- Graph: 3 mesh levels of K-means clusters, 33.8k / 8.4k / 2.1k nodes; grid 42k nodes at
  1°, 675k at 0.25°.

---

## 4 · "Each GPU owns part of the graph; neighbours from other GPUs arrive as copies"

**In one sentence:** Each GPU updates only its own nodes and gets copies of the neighbouring
nodes it needs from the other GPUs before every layer.

**In more detail:**
1. **Split:** the nodes of every layer are divided among the GPUs. Edges that connect nodes
   on different GPUs (dashed) are the problem.
2. **Exchange:** before a layer runs, each GPU sends copies of its border nodes to the GPUs
   that need them. These copies are the *halo*.
3. **Compute:** each GPU then updates only its own nodes, using its own nodes plus the
   copies.

Steps 2 and 3 repeat for every message-passing layer. Gradients are averaged across GPUs
once per training step. The result is the same model, computed in pieces.

**Setting:**
- Illustration, not data.
- Correctness check: distributed training compared with one GPU in float64, for both
  architectures (Interaction Network and Graph Transformer) and both halo backends;
  relative errors below 2e-13 ([`benchmark_results/correctness/`](../benchmark_results/correctness/)).
  The Graph Transformer in that check is the earlier attention-only version; checks of
  Max's full mesh Transformer are on his `Transformer` branch, and we have not reviewed
  their results.

---

## 5 · "A natural first split: the same number of grid nodes per GPU"

**In one sentence:** The obvious split gives each GPU a quarter of the ocean grid, and it
does that almost exactly.

**In more detail:** Coordinate Bisection cuts the ocean grid in half along its longest axis,
then cuts each half again, giving four regions with 10,586–10,588 grid nodes each. Each
mesh node goes to the GPU whose grid nodes it lies over. This was the default before our
work, and it looks perfectly balanced. The next slide shows it isn't.

**Setting:**
- 1° grid, 42,348 ocean grid nodes; 44,238 mesh nodes on three levels.
- Partition of the paper's model from job 10330 (`partitioning/paper-model-1deg-paper-mesh`).

---

## 6 · "Equal grid nodes, unequal work: one GPU does 10% more"

**In one sentence:** Equal grid nodes do not mean equal work: with Coordinate Bisection one
GPU does 10% more work and another 16% less, and our cost model predicts this to within
2 percentage points per GPU.

**In more detail:** Three bars per GPU: grid nodes (all 100%); work from our cost model
(110 / 103 / 103 / 84%); and GPU compute time measured with the profiler (110 / 102 / 102 /
86%, mean of 10 rounds; every 95% CI within ±0.3 percentage points). 98% of the work
is in the mesh layers, and the mesh is not spread over the ocean the
same way the grid is, so balancing the grid leaves the mesh unbalanced. Since every layer
waits for the slowest GPU, the GPU with 110% sets the pace for all four.

**Setting:**
- Paper's model (hidden size 256), 1°, 4 GPUs, Coordinate Bisection.
- Cost-model work: weighted work per GPU summed over all layers (slide 7's formula).
- Measured: GPU kernel time per GPU (matrix multiplies plus other kernels, excluding
  communication), 10 rounds of 5 profiled steps, job 15827 (`ci-profile`). Absolute values:
  722 / 668 / 665 / 559 ms.

---

## 7 · "Span: every layer waits for its slowest GPU"

**In one sentence:** The span adds up, layer by layer, the work of the slowest GPU, because
that is what the training step actually waits for.

**In more detail:**
- **work(gpu, layer) = e · #edges + v · #nodes.** #edges counts the layer's edges that end at
  this GPU's nodes (each runs a small edge network); #nodes counts the nodes it updates (each
  runs a node network). e and v are the multiply-adds of those networks relative to one
  mesh edge: 1.00 and 0.75 in the mesh layers; 0.20 and 0.19 in the grid–mesh layers, whose
  32-feature edges are cheap.
- **span = Σ over layers of passes × max over GPUs of work.** For each layer, take the GPU
  with the most work (the others wait for it), multiply by how often the layer runs in one
  training step, and add up.
- The bar chart shows mesh level 0 under Coordinate Bisection: the dashed boxes are the time
  the other GPUs spend waiting for the busiest one.

**Setting:**
- Paper's model at 1°. Passes per training step, counted by hooking every message-passing
  module during one real training step (`neural_lam/graph_viewer/measure_weights.py`):
  grid→mesh 3, mesh 0: 14, mesh 1: 14, mesh 2: 8, up 3, down 1, mesh→grid 1.
- e and v: multiply-adds of the edge and node networks, counted from the model's layer
  sizes in the same run.
- Cost model file: `neural_lam/graph_viewer/weights/paper_model_cluster_3level.json`.

---

## 8 · "Halo traffic: node copies the busiest GPU receives"

**In one sentence:** Halo traffic counts how many node copies the busiest GPU has to receive
per training step.

**In more detail:**
- **halo(gpu, layer)** is the number of nodes on other GPUs that have an edge of this layer
  into this GPU. Each is counted once, however many of its edges lead into the GPU, because
  one copy serves all of them. In the diagram, GPU B needs two copies, not three.
- **traffic = max over GPUs of Σ over layers of exchanges × halo.** An *exchange* is one
  round of fresh copies. A layer needs a new exchange only when its senders have changed
  since the last one. That is every pass except for grid→mesh, where two of the three passes
  read the same grid states (2 exchanges, 3 passes).

**Setting:**
- Exchanges per training step, counted in the same instrumented run as the passes:
  grid→mesh 2, mesh 0: 14, mesh 1: 14, mesh 2: 8, up 3, down 1, mesh→grid 1.
- Units: node copies per step. In bytes: copies × feature width × 4 bytes (fp32), and the
  backward pass sends the same amount of gradients back.

---

## 9 · "Span dominates the step time"

**In one sentence:** Fitted to measured partitions, the step time is a fixed part plus a
cost per unit of span plus a cost per halo copy, and the span part is by far the largest.

**In more detail:** time ≈ 70 ms + 0.58 µs × span + 0.25 µs × traffic. For Coordinate
Bisection that gives 70 ms fixed + 685 ms span + 1.9 ms traffic = 757 ms; for WAVES,
70 + 622 + 1.9 = 694 ms. Halo traffic is under 0.3% of the step for both. It only matters
when it is extreme: Index Chunks' traffic costs 125 ms. So a good partition is first of all
a balanced one.

**Setting:**
- Paper's model, 1° paper-sized cluster mesh, 4 GPUs; job 10330.
- Fitted (least squares) on 18 measured partitions: 11 real strategies (all in the table at
  the top, plus variants) and 7 artificial ones. R² = 0.98, RMS error 5.0 ms.
- Span and traffic come from the cost model; only the times are measured.

---

## 10 · "Fitted only on artificial partitions, the model predicts real ones"

**In one sentence:** Fitted only on deliberately bad partitions, the model predicts the step
time of all 11 real strategies to within 0.9% on average.

**In more detail:** To check that the model is not just memorising its data, we fitted it on
7 artificial partitions only and predicted the 11 real strategies it had never seen.
Average error 0.9% (RMS 6.6 ms per step), largest 14 ms (1.9%). The artificial partitions
change balance and communication separately, which real strategies do not, so the fit can
tell the two costs apart. Points on the diagonal are perfect predictions.

**Setting:**
- Paper's model, 1° paper-sized cluster mesh, 4 GPUs; job 10330.
- Artificial partitions, all derived from longitude slices: *noise* 1%, 3%, 10%, 30% (that
  share of nodes moved to random GPUs: more halo, same balance); *skew* 10%, 20% (one GPU
  gets that much more work: more span, same halo); skew 10% + noise 3%.
- Fit on the artificial ones: 31 ms + 0.61 µs × span + 0.25 µs × traffic.
- Errors (measured − predicted): Mesh-Anchored Graph Cut −14 ms (the largest),
  Coordinate Bisection −10, Equal-Load Slices and WAVES + SURF +7, WAVES +4, Index Chunks +1.
- Fitting on all 18 gives R² 0.98.

---

## 10b · "WAVES searches for the partition with the shortest predicted step time"

**In one sentence:** WAVES and SURF turn the step-time model from the previous slide into a
partitioner: they keep changing the partition as long as the model predicts a shorter
training step.

**In more detail:**
- **The loop:** propose a change, let the step-time model predict the new step time, keep
  the change only if that time falls; repeat until no change helps. No GPU runs are needed.
- **Start, Equal-Load Slices:** four longitude slices with equal predicted work, the same
  borders in every layer. Predicted 696 ms (Coordinate Bisection: 757 ms).
- **WAVES** (Workload-Aware slicing Via the Estimated Step-time): the change is moving one
  layer's border, so each layer gets its own borders. It also tries four starting longitudes
  and keeps the best. Predicted 694 ms; takes about 5 s.
- **SURF** (Single-node Updates Refining the Frontier): after WAVES, the change is moving one
  node next to a border to the neighbouring GPU. Predicted 693 ms at 1°; it matters more at
  0.25°, where it is our default.
- If asked about the figure: it is schematic, not real data. The strips run along longitude;
  because WAVES's borders are longitudes, a strip shows its partitions faithfully. SURF needs
  the 2-D close-up: on a line, moving one node is the same as moving the border, while in
  2-D single-node moves let the border bend around individual nodes.
- If asked how SURF avoids getting stuck: it scores moves with a smoothed maximum, so GPUs
  just below the busiest one also count, and keeps the best partition under the exact model.

**Setting:**
- Predicted times from the step-time model fitted in job 10330; paper's model, 1°, 4 GPUs.
- Code: `model_bands` and `model_refined` in `neural_lam/graph_viewer/step_model.py`.

---

## 11 · "WAVES gets within 2 ms of the best possible partition"

**In one sentence:** WAVES builds its partition in two steps and ends up within 2 ms of the
best step time any partition could reach under the model.

**In more detail:**
- **Coordinate Bisection:** equal grid nodes, predicted 757 ms.
- **Step 1, Equal-Load Slices:** longitude slices with equal modelled work, the same borders
  for all layers: 696 ms. This step gives almost all of the gain.
- **Step 2, WAVES:** each layer's borders are moved separately while the predicted step time
  keeps falling: 694 ms.
- **Best possible:** every GPU gets exactly a quarter of every layer's work and the least
  traffic of any strategy: 692 ms.

**Setting:**
- Predicted times from slide 9's model; paper's model, 1°, 4 GPUs.
- WAVES takes about 5 s to compute and needs no GPU run.

---

## 12 · "WAVES balances every layer; Coordinate Bisection only the grid"

**In one sentence:** Coordinate Bisection balances the grid but leaves every mesh level about
10% unbalanced; WAVES balances all of them.

**In more detail:** Each map shows one layer coloured by owning GPU; under each map is the
busiest GPU's extra work in that layer. Coordinate Bisection: grid +0.1%, mesh level 0
+10.3%, mesh level 1 +10.7%. WAVES: +0.9%, +0.0%, +0.1%. The mesh levels carry almost all of
the work, so that is where balance pays. WAVES's borders differ slightly per layer, because
each layer's borders are set from its own work.

**Setting:**
- Paper's model, 1°, 4 GPUs; partitions from job 10330.
- "Extra work": the busiest GPU's modelled work in that layer (summed over the layer's
  incoming edge sets, weighted by passes) relative to the mean.
- Mesh level 2 is not shown (Coordinate Bisection +11.4%, WAVES +0.7%).

---

## 13 · "With Coordinate Bisection, three GPUs wait for the fourth"

**In one sentence:** The profiler shows the cost of imbalance directly: with Coordinate
Bisection the less-loaded GPUs spend up to 383 ms per step waiting inside communication.

**In more detail:** For each GPU: time computing, and time inside communication kernels,
which includes waiting for the slowest GPU to be ready. Coordinate Bisection: compute 722 /
668 / 665 / 559 ms, communication 58 / 165 / 171 / 383 ms. The busiest GPU (GPU 1) waits
least, and the lightest (GPU 4) waits most. WAVES: compute 654 / 651 / 657 / 655 ms,
communication 71 / 77 / 64 / 69 ms. Most "communication" under Coordinate Bisection is
waiting, not data transfer. The runs are nearly deterministic: every 95% CI is within
±4.6 ms, so the slide states this instead of drawing the intervals.

**Setting:**
- Paper's model, 1°, 4 GPUs; PyTorch profiler, GPU kernel time per step, mean of 10 rounds
  of 5 profiled steps; job 15827 (`ci-profile`).
- Communication kernels partly overlap computing, so the bars do not add up to the step
  time.

---

## 14 · "WAVES cuts the step time by 9% and balances memory almost perfectly"

**In one sentence:** Measured on the paper's model, WAVES makes a training step 9% shorter
and gives all four GPUs the same memory.

**In more detail:** Time per training step: 781 ms with Coordinate Bisection, 708 ms with
WAVES. Coordinate Bisection takes 1.104× as long (95% CI 1.098–1.110), so WAVES's step is
9.4% shorter. Peak memory per GPU: 6.25–8.07 GiB with Coordinate Bisection, 7.32–7.34 GiB
with WAVES, varying by at most a few MiB between runs. Total work and total memory are the
same; WAVES only distributes them evenly. That evenness also means larger models fit
(slide 16).

**Setting:**
- Paper's model (hidden size 256), 1°, 4 GPUs; jobs 15800 and 15837 (`ci-1deg`), 10
  interleaved rounds each, 20 in total.
- A run is the median of 8 timed steps after 3 warm-up. Bars: mean with a 95% t-interval.
  Speed-up: ratio of means, 95% percentile bootstrap, paired by round.

---

## 15 · "WAVES is at least as fast as every other strategy"

**In one sentence:** All the teammates' strategies plus ours, on the paper's model: no
strategy is faster than WAVES, and every strategy except WAVES + SURF is measurably slower.

**In more detail:** Mean time per training step: WAVES 708 ms, WAVES + SURF 709, Per-Layer
Quadrants (Max) 713, Per-Layer Bisection (Alex) 719, Mesh-Anchored Graph Cut (Nils) 724,
Coordinate Bisection 781. The right-hand column is what decides the ranking: each strategy's
step time relative to WAVES, paired by round. WAVES + SURF is a tie (+0.2%, CI −0.2 to
+0.6); Per-Layer Quadrants +0.7% (CI +0.2 to +1.1), Per-Layer Bisection +1.6%, Mesh-Anchored
Graph Cut +2.2%, Coordinate Bisection +10.4% (CI +9.8 to +11.0) are all slower with 95%
confidence. The per-strategy error bars overlap more than the paired differences suggest
because the second job ran about 2% faster for every strategy; pairing by round removes
that. Index Chunks, PhysicsNeMo's default split by node number, is 18% slower and is left
off the chart.

**Setting:**
- Paper's model, 1°, 4 GPUs; jobs 15800 and 15837 (`ci-1deg`), 20 interleaved rounds.
- Index Chunks from job 10330 (822 ms against WAVES's 696 in that job).

---

## 15b · "At 0.25°, too, WAVES is at least as fast as every other strategy"

**In one sentence:** At the paper's resolution the strategies are closer together, but WAVES
is still the fastest; only WAVES + SURF ties with it, as at 1°.

**In more detail:** Mean time per training step: WAVES 693 ms, WAVES + SURF 695, Per-Layer
Quadrants 696, Coordinate Bisection 708, Per-Layer Bisection 717, Mesh-Anchored Graph Cut
719. Relative to WAVES (paired): WAVES + SURF +0.3% (CI −0.0 to +0.6, a tie), Per-Layer
Quadrants +0.5% (CI +0.1 to +1.0), Coordinate Bisection +2.2%, Per-Layer Bisection +3.5%,
Mesh-Anchored Graph Cut +3.7%. With 10 rounds Per-Layer Quadrants was a tie; 10 more rounds
separated it. Coordinate Bisection loses much less here than at 1° (+2.2% against +10.4%).
The likely reason, not verified with the cost model at 0.25°: the 675k-node grid carries a
much larger share of the work than at 1°, and the grid is what Coordinate Bisection
balances.

**Setting:**
- 0.25° (`global_cluster_analysis`, ~675k grid nodes), hidden size 128, 4 GPUs, batch 1,
  1-step rollout, gradient checkpointing.
- Jobs 15830 and 15876 (`ci-025`), 10 interleaved rounds each; the two jobs agree to within
  1% for every strategy.

---

## 15c · "With WAVES + SURF, the busiest GPU needs the least memory"

**In one sentence:** Every strategy uses the same memory in total; what differs is how much
lands on the busiest GPU, and that is what decides whether a model fits.

**In more detail:** Peak memory of the busiest GPU at 1° (paper's model): WAVES + SURF and
WAVES 7.34 GiB, Per-Layer Bisection 7.41, Mesh-Anchored Graph Cut 7.47, Per-Layer Quadrants
7.50, Coordinate Bisection 8.07. At 0.25° (hidden size 128): WAVES + SURF 7.12, Per-Layer
Quadrants 7.13, WAVES 7.17, Coordinate Bisection 7.45, Per-Layer Bisection 7.46,
Mesh-Anchored Graph Cut 8.22. The average per GPU is the same for all (7.34 and 7.11 GiB).
Why the others are uneven: Coordinate Bisection splits the grid evenly but not the mesh (its
busiest GPU owns 9% more of mesh level 0, as on slide 6). Mesh-Anchored Graph Cut does the
opposite: even mesh, uneven grid (one GPU gets 130% of the grid at 0.25°, where the 675k grid
nodes dominate memory). Per-Layer Bisection has equal node counts in every layer, yet one
GPU needs 0.45 GiB more at 0.25°, probably from unequal edge or halo counts (not verified).

**Setting:**
- Same runs as slides 15 and 15b (20 rounds each); mean over runs. The busiest GPU's peak
  varies by at most 10 MiB between runs. GPU memory 11 GiB.

---

## 16 · "Four GPUs train a model with a five times larger hidden size"

**In one sentence:** The largest model that trains grows from hidden size 64 on one GPU to
320 on four, so the paper's model (256) needs at least three GPUs.

**In more detail:** Largest hidden size that trains at 1°: 1 GPU 64, 2 GPUs 128, 3 GPUs 256,
4 GPUs 320 (384 runs out of memory). On 3 GPUs, the paper's model fits only with WAVES:
Coordinate Bisection's busiest GPU needs about 10% more memory and runs out (its limit is
192). Balance is therefore also what decides which models fit.

**Setting:**
- 1°, paper's layer structure, all widths scaled with the hidden size; batch 1, 1-step
  rollout, gradient checkpointing.
- Hidden sizes tested in steps of 32 to 64; one run per probe; jobs 13057 (1 GPU) and
  13074 (`capacity`), plus the scaling runs of job 13055.
- 4 GPUs at hidden size 320: 9.2 GiB per GPU.

---

## 17 · "On one GPU, our code already cuts the step time by 14%"

**In one sentence:** Even without splitting, our implementation trains 14% faster than the
original code at almost the same memory, so the multi-GPU speed-ups are measured against a
fair baseline.

**In more detail:** Same model, one GPU: the original Njord code takes 834 ms per step, our
code 717 ms (the original takes 1.163× as long, CI 1.162–1.164); peak memory 7.37 vs 7.43
GiB, identical in every run. Both ran through the same launcher and timing loop, each run
in a fresh process, alternating, 10 launches each. The next slide uses our 717 ms as the
one-GPU reference.

**Setting:**
- Hidden size 64 (the largest that fits on one GPU), 1°, batch 1, 1-step rollout, gradient
  checkpointing; 1 GPU; job 15828 (`ci-1gpu`), GPU clocks logged.

---

## 18 · "4 GPUs make a training step 2.6× shorter, communication included"

**In one sentence:** With WAVES, a step of the one-GPU-sized model gets 1.9×, 2.3× and 2.6×
faster on 2, 3 and 4 GPUs, and communication is what keeps it from perfect scaling.

**In more detail:** One GPU 717 ms; 2 GPUs 375 ms (1.91×); 3 GPUs 315 ms (2.28×); 4 GPUs
278 ms (2.58×). The dashed line marks perfect scaling (717 ms / N). The gap grows with the
GPU count because the compute per GPU shrinks while communication does not: from the time
breakdown, matrix multiplies drop from 254 to 137 to 72 ms per step (1, 2, 4 GPUs) while the
busiest GPU's communication time rises from 9 to 58 to 317 ms.

**Setting:**
- Hidden size 64, 1°, batch 1, 1-step rollout, gradient checkpointing; WAVES.
- 1 GPU: 10 fresh launches (job 15828, as slide 17); 2 GPUs: 5 fresh launches (job 15877);
  3 and 4 GPUs: 10 rounds in one process (job 15803, `ci-extra`). Inside one process, models
  rebuilt after the first run at a different speed on 1 and 2 GPUs (2 GPUs: 379 ms, then
  452 ms), not on 3 and 4, hence fresh launches for 1 and 2. Breakdown from jobs 13153 and
  13154.

---

## 18b · "At hidden size 128, going from 2 to 4 GPUs makes a step 1.71× shorter"

**In one sentence:** For a model twice as wide as on slide 18, adding GPUs pays off much
better: 4 GPUs are 1.71× faster than 2, and the last step from 3 to 4 GPUs reaches 97% of
the ideal.

**In more detail:** 2 GPUs 625 ms, 3 GPUs 476 ms, 4 GPUs 367 ms. 2 → 4 is 1.71× (85% of the
ideal 2×); 3 → 4 is 1.30× (97% of the ideal 1.33×). At hidden size 64 (slide 18) the same
3 → 4 step gains only 13%: a wider model has more computation per GPU for the same
communication pattern, so communication is a smaller share of the step. Every launch is
within 2 ms of the others.

**Setting:**
- Hidden size 128 (the largest that fits on 2 GPUs), 1°, WAVES, batch 1, 1-step rollout,
  gradient checkpointing.
- Job 15865 (`ci-scaling-w128`): 5 fresh-process launches per GPU count, interleaved; GPU
  clocks logged (steady, no throttling).

**If asked about the paper's hidden size (256):** it fits only on 3 and 4 GPUs. From 3 to 4
GPUs a step went from 938 to 702 ms, 1.34× against the ideal 1.33×, and the same in a
second job on another node (932 → 704 ms). We left it off the slides because we can't
explain near-perfect efficiency yet. Ruled out: imbalance (WAVES is within 0.1% of a perfect
split at both GPU counts) and memory pressure (no allocator retries at 3 GPUs, where the
GPUs use 10.3 of 11 GiB). Our step-time model predicts 97%, but its fixed overhead was
fitted only on 4-GPU runs, so it can't tell whether that overhead really stays fixed. Jobs
15885 and 15889.

---

## 19 · "Split over 4 GPUs, the paper's 7-step training fits at 0.25°"

**In one sentence:** At the paper's 0.25° resolution, one GPU can't train even a single
forecast step, but four GPUs fit the paper's 7-step training with memory to spare.

**In more detail:** The paper trains the model to forecast 7 steps ahead from its own
forecasts, with the loss over all 7. That rollout training is what keeps multi-day forecasts
from drifting. Peak memory per GPU on 4 GPUs: 1 step 7.1 GiB (0.69 s per training step),
4 steps 8.0 GiB (2.79 s), 7 steps 8.9 GiB (4.89 s), against 11 GiB available; each time is
the mean of 10 rounds, and the first round is about 2% slower in each configuration. Gradient
checkpointing keeps memory almost flat as the rollout grows, and time grows linearly
(about 0.7 s per rollout step).

**Setting:**
- 0.25°: `global_cluster_analysis` graph (~675k grid nodes), 30-day analysis subset,
  1-week period.
- Paper's layer structure at half its hidden size (128); hidden size 256 does not fit at
  0.25° in fp32 even on 4 GPUs.
- 4 GPUs, WAVES + SURF, batch 1, gradient checkpointing.
- Job 15803 (`ci-extra`, cases `ci-q128-ar1`, `ci-q128-ar4`, `ci-q128-ar7`).
- 1 GPU: the original model runs out of memory at hidden sizes 64, 96 and 128 (job 13057).

---

## 20 · "PhysicsNeMo's halo exchange is 3% faster than our point-to-point version"

**In one sentence:** NVIDIA's PhysicsNeMo halo exchange is slightly faster than our own
point-to-point version, so it is the default.

**In more detail:** We implemented the halo exchange twice: with PhysicsNeMo's
distributed-graph primitives, and with our own NCCL point-to-point sends and receives. Paper's
model on 4 GPUs: 705.5 ms vs 727.5 ms; point-to-point takes 3.1% longer (CI 2.9–3.3%). Both
produce the same results as one GPU.

**Setting:**
- Paper's model, WAVES partition, 1°, 4 GPUs, batch 1, 1-step rollout, gradient
  checkpointing; the two backends interleaved round by round, 10 rounds.
- Job 15809 (`ci-backends`).

---

## 21 · "The Graph Transformer trains 1.6× faster with 32% less memory"

**In one sentence:** Swapping the per-edge neural networks for attention makes a training
step 1.6× faster with a third less memory.

**In more detail:** The Interaction Network runs a small neural network on every edge. The
Graph Transformer instead projects every node once and computes cheap dot products per
edge, then applies a feed-forward network per node. This is Max's full mesh Transformer
(pre-norm attention and a node-wise FFN with residuals, final decoder LayerNorm). Paper's
hidden sizes on 4 GPUs: 708 ms and 7.3 GiB against 441 ms and 5.0 GiB; the Interaction
Network takes 1.61× as long (CI 1.60–1.62). The earlier, attention-only transformer was
faster (316 ms, 3.6 GiB); the FFN adds work per node. If asked about forecast accuracy,
see slide 22b for the preliminary validation curves.

**Setting:**
- Paper's hidden sizes (256 / 128 / 32), 1°, 4 GPUs, WAVES, batch 1, 1-step rollout,
  gradient checkpointing.
- Graph Transformer: job 15864 (`ci-transformer`), 10 interleaved rounds, on `main` at
  a504061. Interaction Network: jobs 15800 and 15837. Unpaired bootstrap, since the
  architectures ran in different jobs.

---

## 22 · "For the Graph Transformer, the partition matters less"

**In one sentence:** Coordinate Bisection costs the Interaction Network 10% but the Graph
Transformer only 3%.

**In more detail:** How much longer a step takes with Coordinate Bisection than with WAVES,
paper's hidden sizes, 4 GPUs: Interaction Network +10.4% (CI 9.8–11.0), Graph Transformer
+3.0% (CI 2.8–3.3; 454 vs 441 ms). We have not analysed why. Coordinate Bisection leaves the
mesh nodes as unbalanced as the mesh edges (its busiest GPU owns 9% more of mesh level 0,
slide 6), so "the transformer's work is per node" does not explain it on its own. More
likely, a larger share of the transformer's shorter step is in parts that every partition
handles equally, such as the grid layers and the fixed per-step overhead. Our step-time
model describes the Interaction Network only, so it can't check this.

**Setting:**
- Paper's hidden sizes, 1°, 4 GPUs, batch 1, 1-step rollout, gradient checkpointing; jobs
  15800 and 15837 (Interaction Network, 20 rounds) and 15864 (Graph Transformer, 10 rounds);
  ratios paired by round within each architecture.

---

## 22b · "Transformer validation error remains lower with hidden dimension 128"

**In one sentence:** The Transformer has lower validation MSE than the
Interaction Network after each completed epoch in this single-seed run.

**In more detail:** At epoch 17, the Transformer reaches 0.05018 and the
Interaction Network 0.05123 standardized validation MSE. The Interaction
Network job timed out during epoch 18. The Transformer completed 20 epochs,
reaching 0.04862 at its best epoch. Its standardized test RMSE was 0.2380
against 0.2726 for persistence. The Interaction Network did not reach test
evaluation, so a held-out accuracy comparison and a confidence interval
remain outstanding.

**Setting:**
- 0.25° analysis data, hidden widths 128/64/64/16, four GTX 1080 Tis,
  PhysicsNeMo halo exchange, RCB partition, batch 1 and one-day forecasts.
- One seed per model (42), 132 training windows and 28 validation windows.
  Validation MSE averages standardized per-variable MSE with spatial weights.
  Jobs 16218 and 16544 used the Transformer branch at 85f2df3.

---

## 23 · "Takeaways"

**In one sentence:** Four GPUs fit a 5× larger model than one, WAVES cuts the training step
by 9%, WAVES + SURF balances memory to within 0.3%, and the Graph Transformer makes training
1.6× faster.

**In more detail:**
- **5× larger hidden size fits on four GPUs than on one** (320 against 64, on 11 GB
  GTX 1080 Ti cards), measured with the paper's Interaction Network, not the Transformer.
  If asked about speed: on the small model the speed-up is limited by communication
  (2.6× on 4 GPUs).
- **9% shorter training step with WAVES** than with Coordinate Bisection (781 → 708 ms;
  paper's model, 4 GPUs), from a partition chosen by the step-time model, with peak memory
  balanced to within 0.4% across GPUs.
- **0.3% memory spread with WAVES + SURF:** the gap between the fullest and the emptiest
  GPU's peak memory, as a share of the mean, at 0.25° with hidden size 128 on 4 GPUs
  (worst of 20 runs 0.28%, mean 0.25%). If asked: WAVES alone leaves 1.6% there; at 1° both
  are below 0.4%.
- **1.6× faster training step with the Graph Transformer** than with the paper's
  Interaction Network (708 → 441 ms), using 32% less GPU memory; paper's hidden sizes,
  4 GPUs. For it, the partition matters less.

**Setting:** as on the slides referenced above (16, 14, 15c, 21); memory spread from jobs
15830 and 15876 (`ci-025`).
