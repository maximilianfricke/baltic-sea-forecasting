# Speaker notes: Scaling ML Ocean Forecasting with Multi-GPU Parallelism

Notes for [`scaling-ml-ocean-forecasting.pdf`](scaling-ml-ocean-forecasting.pdf), one section
per slide: the point in one sentence, a fuller explanation, the exact experimental setting,
and the questions most likely to come up. Numbers come from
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
- **Measurement:** each strategy runs 3 times, shuffled and interleaved with the other
  strategies in the same job. Each run has 3 warm-up steps (2 at 0.25°), then 19–26 timed
  steps with the GPUs synchronised. Reported time is the median of all timed steps.
  Reported memory is PyTorch's peak allocated memory on the busiest GPU.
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

**Likely questions:** none at this point.

---

## 2 · "One GTX 1080 Ti cannot train even 40% of the paper's model"

**In one sentence:** On one of our GPUs the model only fits at a quarter of the paper's
hidden size, which is why we need several GPUs.

**In more detail:** Hidden size is the number of features per mesh node; the paper uses 256.
We tried sizes in steps of 32 on one GPU. Hidden size 64 trains, using 7.4 GiB of the 11 GB,
and 96 already runs out of memory. 96 is 37.5% of the paper's 256, hence "not even 40%". At
0.25° nothing fits on one GPU, not even hidden size 64.

**Setting:**
- Original (unpartitioned) model on 1 GPU, paper's layer structure, all widths scaled with
  the hidden size; 1° graph and data; batch 1, 1-step rollout, gradient checkpointing.
- Hidden sizes 64, 96, 128, 160, 192, 256 tried at 1°: only 64 trains. At 0.25°, 64, 96 and
  128 all run out of memory.
- Job 13057 (`scaling-1gpu`).

**Likely questions:**
- *Why not use bf16 or a bigger GPU, like the paper?* The GTX 1080 Ti has no fast bf16, and
  these are the GPUs we have. Fitting a large model on many small GPUs is the point of the
  project.
- *Why does memory grow so fast with hidden size?* Activations dominate: every edge of the
  mesh stores hidden-size-wide messages for the backward pass, and there are about 300k
  mesh edges at 1°.
- *Does gradient checkpointing not fix this?* It is already on. With a 1-step rollout it
  saves almost nothing (see slide 19 for longer rollouts).

---

## 3 · "Setup: the paper's model on four student GPUs"

**In one sentence:** Everything that follows runs the paper's model on one node with four
11 GB GPUs, and every number is a median over many timed training steps.

**In more detail:** The four cards are the hardware, the model, the graph and how we
measure. The measurement card is the one to dwell on. Each strategy runs 3 times in a job,
and every run times 19–26 training steps, so a number rests on at least 57 timed steps. The
runs of different strategies are interleaved in a new random order every round, so slow
periods on the node hit every strategy equally.

**Setting:** see "Standard setting" above.
- Hardware: 4× GTX 1080 Ti, one node, fp32, PyTorch + PhysicsNeMo.
- Model: 6 decoder processor layers; hidden size 256, grid and mesh-node features 128,
  grid–mesh edge features 32.
- Graph: 3 mesh levels of K-means clusters, 33.8k / 8.4k / 2.1k nodes; grid 42k nodes at
  1°, 675k at 0.25°.

**Likely questions:**
- *Why only 3 runs?* Each run is 19–26 timed steps, and steps within a run vary by well
  under 1%. Between runs, the variation is up to 5% in some jobs. Interleaving spreads that
  over all strategies, so rankings are reliable but differences under about 2% are not.
- *Why the median and not the mean?* It ignores the occasional slow step (e.g. a step that
  coincides with data loading or another process).
- *Why fp32?* The GTX 1080 Ti has no fast half-precision or bf16 compute.
- *What is a K-means cluster mesh?* Mesh nodes are cluster centres of the ocean grid points,
  built level by level; it follows the coastline instead of covering land.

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

**Likely questions:**
- *Is it data parallelism?* No. Every GPU works on the same sample; the model's graph is
  split (graph or model parallelism). Data parallelism would need the whole model on every
  GPU, which does not fit.
- *Does the split change the result?* No: it matches one GPU to round-off (float64 errors
  below 2e-13).
- *Who does the exchange?* PhysicsNeMo's distributed-graph primitives by default, or our own
  point-to-point sends (slide 20).
- *How is the backward pass handled?* The exchange is differentiable: gradients of the
  copies flow back to their owners in the reverse exchange.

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

**Likely questions:**
- *Why is the Pacific split the way it is?* The cuts are straight lines in the coordinate
  system, placed at the median; they ignore coastlines.
- *Why balance grid nodes?* The data and the loss live on the grid, so it is the natural
  first guess, and it is what simple partitioners do.

---

## 6 · "Equal grid nodes, unequal work: one GPU does 10% more"

**In one sentence:** Equal grid nodes do not mean equal work: with Coordinate Bisection one
GPU does 10% more work and another 16% less, and our cost model predicts this exactly.

**In more detail:** Three bars per GPU: grid nodes (all 100%); work from our cost model
(110 / 103 / 103 / 84%); and GPU compute time measured with the profiler (111 / 103 / 102 /
84%). 98% of the work is in the mesh layers, and the mesh is not spread over the ocean the
same way the grid is, so balancing the grid leaves the mesh unbalanced. Since every layer
waits for the slowest GPU, the GPU with 110% sets the pace for all four.

**Setting:**
- Paper's model (hidden size 256), 1°, 4 GPUs, Coordinate Bisection.
- Cost-model work: weighted work per GPU summed over all layers (slide 7's formula).
- Measured: GPU kernel time per GPU (matrix multiplies plus other kernels, excluding
  communication) over 5 profiled steps, job 13113 (`breakdown`, case `bd-w256-4gpu`).
  Absolute values: 738 / 683 / 678 / 560 ms.

**Likely questions:**
- *Why is the mesh unbalanced if the grid is balanced?* The mesh nodes are not spread over
  the ocean in the same proportions as the grid nodes, so a quarter of the grid can hold
  more or less than a quarter of the mesh, and the mesh carries 98% of the work.
- *How can the model be this exact?* The work is mostly matrix multiplies whose cost is
  proportional to the number of edges and nodes; the model counts exactly those, weighted by
  the network sizes.
- *Is 10% a lot?* Every layer waits for that GPU, so the whole step runs at its pace: about
  10% of the compute time is lost (slide 14 shows the waiting).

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

**Likely questions:**
- *Why does mesh 0 run 14 times?* The posterior encoder and the prior each pass through it
  once per processor layer, and the 6-layer decoder passes through it on the way up and on
  the way down.
- *Why max and not the mean?* Each layer ends with an exchange, so no GPU can start the next
  layer before all have finished this one.
- *Why not use an imbalance ratio (max/mean)?* On a fixed graph the mean is the same for
  every partition, so the ratio only rescales; span keeps its units and so compares graphs
  and GPU counts.
- *Where does 0.75 come from?* The edge network takes three vectors (sender, receiver, edge)
  and the node network two, each followed by one square layer: 3+1 = 4 against 2+1 = 3 units
  of hidden size².
- *"Span" as in work–span?* Yes: the term from the work–span model of parallel computing,
  the work on the critical path.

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

**Likely questions:**
- *Why the busiest GPU and not the total?* Exchanges are synchronised, so the GPU with the
  most to receive sets the pace, as with work.
- *Why not the edge cut?* The edge cut counts edges; a node with five edges into another
  GPU counts five times but is copied once. The halo counts what is actually sent.
- *How big is it in practice?* For the reasonable strategies, 4k–9k copies per step on the
  paper's model; Index Chunks 495k.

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

**Likely questions:**
- *What is in the fixed 70 ms?* Work no partition changes: kernel launches, the gradient
  all-reduce, the optimizer step, and per-step overhead. (Gradient all-reduce plus
  optimizer are under 5% of the step.)
- *Why is traffic so cheap?* A few thousand copies of 128–256 floats is a few MB per step
  over PCIe, against hundreds of ms of compute.
- *Is a linear model justified?* The prediction test on the next slide is the check: it
  predicts partitions it was not fitted on to within 1%.
- *Why bars and not measured times here?* This slide splits the predicted time into its
  parts; measured times follow on slides 10 and 13.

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

**Likely questions:**
- *Why fit on bad partitions?* They vary span and halo independently and over a wide range;
  real strategies tie the two together (low halo tends to come with high span).
- *Is 6.6 ms good?* Runs of the same strategy vary by a few ms between rounds, so the error
  is close to the measurement noise.
- *Which strategy is predicted worst?* Mesh-Anchored Graph Cut, 14 ms faster than
  predicted.
- *The constant differs from slide 9 (31 vs 70 ms)?* The artificial partitions span a
  narrower range of total work, so the constant and the span cost trade off; the
  predictions are what we test, not the individual coefficients.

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

**Likely questions:**
- *Why does step 2 add so little?* Equal work per slice already leaves every layer within a
  few percent; step 2 removes the rest. It matters more on other graphs and GPU counts.
- *Why longitude slices?* They are simple, keep each GPU's region compact (little halo), and
  wrap around the globe without a seam.
- *What is SURF?* An optional third step: after WAVES, move single border nodes while the
  predicted time falls (WAVES + SURF). It ties with WAVES at 1° and is the default at 0.25°.
- *Is "best possible" really a lower bound?* Under the model, yes: no partition can have less
  than a quarter of each layer's work on its busiest GPU.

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

**Likely questions:**
- *Why is the grid +0.9% under WAVES, worse than Coordinate Bisection?* WAVES balances work,
  not nodes; the grid layers' work is small (cheap 32-feature edges), so a small grid
  imbalance costs almost nothing.
- *Do different borders per layer cost communication?* A little: edges between layers then
  cross GPU borders. The model includes that traffic, and it stays small (slide 9).

---

## 13 · "WAVES trains 10% faster and balances memory almost perfectly"

**In one sentence:** Measured on the paper's model, WAVES makes a training step 10% faster
and gives all four GPUs the same memory.

**In more detail:** Time per training step: 790 ms with Coordinate Bisection, 714 ms with
WAVES (10.6% faster in speed, a 9.6% shorter step). Peak memory per GPU: 6.25–8.07 GiB with
Coordinate Bisection, 7.32–7.34 GiB with WAVES. Total work and total memory are the same;
WAVES only distributes them evenly. That evenness also means larger models fit (slide 16).

**Setting:**
- Paper's model (hidden size 256), 1°, 4 GPUs; job 13055 (`scaling-1deg`, case `w256-4gpu`).
- Median of 3 interleaved runs per strategy; peak memory per GPU from run 1.

**Likely questions:**
- *Slide 11 predicted 757 vs 694 ms; why 790 vs 714 here?* Different job (13055 vs 10330) on
  a different day. Absolute times drift by a few percent between jobs, so we compare
  strategies only within a job. In job 10330 the measured times were 749 vs 696 ms.
- *Is 10% worth it?* It comes for free (5 s of CPU time, no code change in the model), and
  it is the difference between fitting and not fitting some model sizes (slide 16).
- *"10%" here, "11%" on the takeaways?* 790/714 = 1.106: 10.6% higher throughput, rounded
  differently on the two slides.

---

## 14 · "With Coordinate Bisection, three GPUs wait for the fourth"

**In one sentence:** The profiler shows the cost of imbalance directly: with Coordinate
Bisection the less-loaded GPUs spend up to 412 ms per step waiting inside communication.

**In more detail:** For each GPU: time computing, and time inside communication kernels,
which includes waiting for the slowest GPU to be ready. Coordinate Bisection: compute 738 /
683 / 678 / 560 ms, communication 58 / 169 / 179 / 412 ms. The busiest GPU (GPU 1) waits
least, and the lightest (GPU 4) waits most. WAVES: compute 664 / 666 / 665 / 656 ms,
communication 68 / 61 / 65 / 85 ms on every GPU. Most "communication" under Coordinate
Bisection is waiting, not data transfer.

**Setting:**
- Paper's model, 1°, 4 GPUs; PyTorch profiler, GPU kernel time summed over 5 profiled
  steps and averaged per step; job 13113 (`breakdown`, case `bd-w256-4gpu`).
- Communication kernels partly overlap computing, so the bars do not add up to the step
  time.

**Likely questions:**
- *Why does communication include waiting?* An NCCL receive starts when the receiver calls
  it and finishes when the sender has sent, so a GPU that arrives early spends the
  difference inside the kernel.
- *How much is pure transfer?* Roughly the WAVES level: 60–85 ms per step for the
  paper's model.

---

## 15 · "WAVES is at least as fast as every other strategy"

**In one sentence:** All the teammates' strategies plus ours, on the paper's model: WAVES
and WAVES + SURF are at the top, Coordinate Bisection at the bottom.

**In more detail:** Time per training step: WAVES + SURF 709 ms, WAVES 714, Per-Layer
Quadrants (Max) 722, Mesh-Anchored Graph Cut (Nils) 733, Per-Layer Bisection (Alex) 736,
Coordinate Bisection 790. The top four are within the run-to-run variation, so the honest
statement is "at least as fast": the strategies that balance every layer are all good, and
ours gets there from the model without tuning. Index Chunks, PhysicsNeMo's default split by
node number, is 18% slower and is left off the chart.

**Setting:**
- Paper's model, 1°, 4 GPUs; job 13055 (`scaling-1deg`, case `w256-4gpu`); median of 3
  interleaved runs each.
- Index Chunks from job 10330 (822 ms against WAVES's 696 in that job).

**Likely questions:**
- *Why is WAVES + SURF not the default at 1°?* It ties with WAVES (5 ms, within noise), and
  WAVES is simpler; at 0.25° SURF is the default.
- *Why is Index Chunks so slow?* Node numbers are not geographic, so neighbours land on
  different GPUs: 495k halo copies per step, about 65× the others.
- *Do METIS-style partitioners not minimise communication?* They minimise the edge cut,
  which matters little here; they leave the mesh levels unbalanced when they partition only
  one level.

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

**Likely questions:**
- *Why not exactly 4× on 4 GPUs?* Every GPU also holds the halo copies, the model
  parameters and optimiser state, and per-step buffers that do not shrink with the split.
- *What about 0.25°?* Nothing fits on one GPU; on four GPUs half the paper's widths (128)
  fit.

---

## 17 · "On one GPU, our code is already 14% faster than the original"

**In one sentence:** Even without splitting, our implementation trains 14% faster than the
original code at the same memory, so the multi-GPU speed-ups are measured against a fair
baseline.

**In more detail:** Same model, one GPU: the original Njord code takes 830 ms per step, our
code 713 ms; peak memory 7.37 vs 7.43 GiB. Both ran through the same launcher and timing
loop, each run in a fresh process, alternating between the two, three runs each; every run
was within 1 ms of its median. The next slide uses our 713 ms as the one-GPU reference.

**Setting:**
- Hidden size 64 (the largest that fits on one GPU), 1°, batch 1, 1-step rollout, gradient
  checkpointing; 1 GPU; job 13206 (`diag-launcher`), GPU clocks logged (steady, no
  throttling).

**Likely questions:**
- *Why is your code faster on one GPU?* Not investigated in depth. It is the same
  computation (identical losses) through a different implementation of the message-passing
  layers; we report it, we do not claim credit for a specific optimisation.
- *Earlier numbers showed ~845 ms for your code on one GPU?* Those came from our benchmark
  script, which rebuilds models inside one process. On one GPU every rebuilt model runs
  about 15% slower than the first, for reasons we have not found. Normal training builds one
  model per process, so the launcher measurement is the representative one. Multi-GPU runs
  do not show the effect.
- *Is the comparison fair?* Yes: same launcher, same data, same timing code, interleaved
  runs, and the same number of runs.

---

## 18 · "4 GPUs make a training step 2.6× shorter, communication included"

**In one sentence:** With WAVES, a step of the one-GPU-sized model gets 1.9×, 2.3× and 2.6×
faster on 2, 3 and 4 GPUs, and communication is what keeps it from perfect scaling.

**In more detail:** One GPU 713 ms; 2 GPUs 379 ms (1.9×); 3 GPUs 316 ms (2.3×); 4 GPUs
279 ms (2.6×). Dashed lines mark perfect scaling (713 ms / N). The gap grows with the GPU
count because the compute per GPU shrinks while communication does not: from the time
breakdown, matrix multiplies drop from 254 to 137 to 72 ms per step (1, 2, 4 GPUs) while the
busiest GPU's communication time rises from 9 to 58 to 317 ms.

**Setting:**
- Hidden size 64, 1°, batch 1, 1-step rollout, gradient checkpointing; WAVES.
- 1 GPU: our code through the launcher (job 13206, as slide 17); 2–4 GPUs: job 13055
  (`scaling-1deg`, cases `w64-2gpu` to `w64-4gpu`); breakdown from jobs 13153 and 13154.

**Likely questions:**
- *Why use the small model for scaling?* It is the only size that fits on one GPU, so it is
  the only one with a one-GPU reference. Larger models are measured from the smallest GPU
  count that fits: hidden size 128 goes from 638 ms on 2 GPUs to 362 ms on 4 (1.8×), the
  paper's model from 919 ms on 3 GPUs to 714 ms on 4 (1.3×).
- *Wouldn't a bigger model scale better?* Usually yes (more compute per byte sent), but the
  bigger ones don't fit on fewer GPUs, so there is nothing to compare against.
- *Would more GPUs help?* Our cluster allows 4 per job. The small model is already
  communication-bound on 4.

---

## 19 · "Split over 4 GPUs, the paper's 7-step training fits at 0.25°"

**In one sentence:** At the paper's 0.25° resolution, one GPU can't train even a single
forecast step, but four GPUs fit the paper's 7-step training with memory to spare.

**In more detail:** The paper trains the model to forecast 7 steps ahead from its own
forecasts, with the loss over all 7. That rollout training is what keeps multi-day forecasts
from drifting. Peak memory per GPU on 4 GPUs: 1 step 7.1 GiB (0.7 s per training step),
4 steps 8.0 GiB (2.8 s), 7 steps 8.9 GiB (4.9 s), against 11 GiB available. Gradient
checkpointing keeps memory almost flat as the rollout grows, and time grows linearly
(about 0.7 s per rollout step).

**Setting:**
- 0.25°: `global_cluster_analysis` graph (~675k grid nodes), 30-day analysis subset,
  1-week period.
- Paper's layer structure at half its hidden size (128); hidden size 256 does not fit at
  0.25° in fp32 even on 4 GPUs.
- 4 GPUs, WAVES + SURF, batch 1, gradient checkpointing.
- Jobs 13074 (`scaling-025`, 1 step) and 13121 (`settings-extra`, 4 and 7 steps).
- 1 GPU: the original model runs out of memory at hidden sizes 64, 96 and 128 (job 13057).

**Likely questions:**
- *Why half the hidden size?* At 256 the model does not fit at 0.25° in fp32 on four 11 GB
  GPUs. With bf16 or more GPUs it would.
- *Why not 7 steps at 1°?* The 1° sample data's validation split has only 8 days.
- *How long would real training take?* At 4.9 s per step, about 2 hours per 1,500 samples;
  a full training run on this hardware is a matter of days, not hours.
- *What does checkpointing cost?* With a 1-step rollout it costs about a third of the time
  (paper's model: 714 vs 486 ms without) and saves nothing; with 4+ steps it is required.

---

## 20 · "Two ways to exchange the halo: PhysicsNeMo matches or beats point-to-point"

**In one sentence:** NVIDIA's PhysicsNeMo halo exchange is never slower than our own
point-to-point version, so it is the default.

**In more detail:** We implemented the halo exchange twice: with PhysicsNeMo's
distributed-graph primitives, and with our own NCCL point-to-point sends and receives. Paper's
model on 4 GPUs: 714 ms vs 722 ms (equal within noise). Hidden size 128 on 2 GPUs: 638 vs
713 ms, PhysicsNeMo 12% faster. Both produce the same results as one GPU.

**Setting:**
- WAVES partition, 1°, batch 1, 1-step rollout, gradient checkpointing; median of 3
  interleaved runs.
- Job 13084 (`settings-1deg`, cases `p2p` and `w128-2gpu-p2p`) against the PhysicsNeMo runs
  of job 13055.

**Likely questions:**
- *Why is PhysicsNeMo faster on 2 GPUs?* Likely fewer, larger messages and better overlap
  with computation; we did not profile the difference.
- *Then why keep point-to-point?* It has no PhysicsNeMo dependency and is easier to
  inspect; for 4 GPUs it is equally fast.

---

## 21 · "The Graph Transformer trains 2.3× faster with half the memory"

**In one sentence:** Swapping the per-edge neural networks for attention makes a training
step 2.3× faster with half the memory, though we have not yet checked forecast accuracy.

**In more detail:** The Interaction Network runs a small neural network on every edge. The
Graph Transformer instead projects every node once and computes cheap dot products per
edge: about 6× fewer multiply-adds in the mesh layers. Paper's hidden sizes on 4 GPUs:
714 ms and 7.3 GiB against 316 ms and 3.6 GiB. Distributed training of the transformer
matches one GPU, like the Interaction Network. The red banner is there because we compare
speed only: whether it forecasts as well is untested.

**Setting:**
- Paper's hidden sizes (256 / 128 / 32), 1°, 4 GPUs, WAVES, batch 1, 1-step rollout,
  gradient checkpointing.
- Job 13124 (`transformer`, case `w256-4gpu`) against job 13055.

**Likely questions:**
- *Is it as accurate?* Unknown. A fair test needs both models trained to convergence on the
  same data and compared on held-out forecasts; Max's Transformer branch has a 200-day
  training study, but no results are committed yet.
- *Why does it use half the memory?* No hidden-size-wide messages are stored per edge for
  the backward pass, only per-node projections and per-edge attention weights.
- *Does it scale?* At hidden size 128 it gains little from 2 to 4 GPUs (303 → 282 ms): there
  is so little compute that communication dominates.

---

## 22 · "For the Graph Transformer, the partition barely matters"

**In one sentence:** WAVES gains 11% on the Interaction Network but only 3% on the Graph
Transformer, because the transformer's work is in its nodes rather than its edges.

**In more detail:** How much faster WAVES is than Coordinate Bisection on the paper's
hidden sizes, 4 GPUs: Interaction Network 790 → 714 ms (11%), Graph Transformer 325 →
316 ms (3%). Our step-time model counts work per edge. The transformer's heavy work is per
node (projections), and nodes are what Coordinate Bisection balances, so there is little
left to gain. The accuracy banner applies here too.

**Setting:**
- Paper's hidden sizes, 1°, 4 GPUs, batch 1, 1-step rollout, gradient checkpointing; jobs
  13055 and 13124 (`w256-4gpu`); median of 3 interleaved runs.

**Likely questions:**
- *Could WAVES be adapted?* Yes: the cost model takes per-edge and per-node weights, so a
  transformer cost model would weight nodes more. We did not build one.
- *At hidden size 128?* All strategies tie for the transformer.

---

## 23 · "Takeaways"

**In one sentence:** A simple model of the training step was enough to build a partition
that trains faster, balances memory and lets the paper's model and training setup run on
consumer GPUs.

**In more detail:**
- **11% faster training with WAVES** (paper's model, 4 GPUs, 790 → 714 ms), from a partition
  chosen by the step-time model, with peak memory balanced to within 0.4% across GPUs.
- **5× larger hidden size on four GPUs than on one** (320 against 64); the speed-up on the
  small model is limited by communication (2.6× on 4 GPUs).
- **7 rollout steps fit at 0.25°:** the paper's training setup runs on four 11 GB GPUs, at
  half the hidden size.
- **Graph Transformer, 2.3× faster** with half the memory, greyed out until its forecast
  accuracy is tested.

**Setting:** as on the slides referenced above (13, 16, 18, 19, 21).

**Likely questions:**
- *What would you do next?* Test the Graph Transformer's accuracy; a cost model for the
  transformer; find the cause of the in-process slowdown on one GPU; try more GPUs where
  the cluster allows it.
- *Does WAVES generalise to other graphs and GPU counts?* It only needs the graph and a cost
  model of the network; we tested 2–4 GPUs, at 1° and 0.25°. WAVES is faster than Coordinate
  Bisection in 19 of 23 configurations; the exceptions are ties (within 0.5%), and one case,
  0.25° at hidden size 64 on 2 GPUs, where Coordinate Bisection is 1.6% faster.
- *How expensive is the cost model to build?* One instrumented training step on CPU to
  count passes and exchanges, plus the layer sizes; no GPU timing runs are needed to use it.
  The time coefficients (slide 9) come from one benchmark job, and only to check it.
