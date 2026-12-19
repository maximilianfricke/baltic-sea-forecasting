# Speaker notes: the intuition behind the slides

Page numbers = real PDF pages of `scaling-ml-ocean-forecasting-updated.pdf`.

## The big picture (know this cold)

- **The model:** ocean grid cells → encoder onto a coarser **mesh** (3 levels) → many rounds
  of message passing on the mesh → decoder back to the grid. The mesh carries information
  over long distances. Almost all compute is on the mesh: wide features, run 14 times per step.
- **Why split it:** one 11 GB GPU only fits a quarter of the paper's model width. Ensembles
  don't help, because every GPU still needs the whole model.
- **How splitting works:** every node is **owned** by one GPU, which updates it. Edges that
  cross GPUs need the neighbour's state, so before each layer the owner sends a copy (the
  **halo**). Same maths as one GPU, just computed in pieces.
- **The catch:** before every layer all GPUs exchange halos, so every layer runs at the
  speed of the **slowest GPU**. A partition is good if every GPU gets the same *work* in
  *every layer*.
- **Our contribution:** a cost model that predicts step time from a partition alone, and
  **WAVES**, which searches for the partition the model says is fastest.

## p. 14 · Ownership and halo
Owner = the only GPU that updates a node (and computes all edges arriving at it). Halo =
read-only copies of foreign neighbours, refreshed every layer.
- *Same results as 1 GPU?* Yes, checked in float64 to ~1e-13.

## p. 15 · Coordinate Bisection, the natural first split
Cut the grid in half with a plane, then each half again → 4 regions with equal grid nodes.
The mesh just follows the same cuts. Looks perfectly fair.

## p. 16 · Equal grid nodes ≠ equal work
**Intuition:** the grid is a lat–lon grid, so it packs many cells near the poles (cells get
smaller there). The mesh was built by K-means weighted by **area**, so mesh nodes are spread
evenly over the ocean surface. Equal grid nodes therefore ≠ equal ocean area ≠ equal mesh.
And the mesh is where the work is. The GPU covering more ocean area gets more mesh → more work.
- The profiler agrees with the cost model, which is why we trust the model later.

## p. 17 · Span
Each layer waits for its busiest GPU, so the time of a layer is the *max*, not the average.
Add that up over all layers (weighted by how often each layer runs) → span. Work per GPU =
its edges and nodes, weighted by how expensive their small networks are.

## p. 18 · Halo traffic
How many node copies the busiest GPU must receive. A node counts once even if it has several
edges into the GPU (one copy serves all).

## p. 19 · Span dominates
Fit: time = fixed + a·span + b·traffic. Traffic is tiny. **Intuition:** borders are lines on
a 2-D surface, so the halo (the border) is small compared with the area each GPU computes,
like perimeter vs area. So: **balance first, communication second.**
- *What's the fixed part?* Things no partition changes: optimizer, gradient sync, launch overhead.

## p. 20 · The model predicts strategies it never saw
Like a train/test split: fitted only on 7 deliberately bad partitions (some unbalanced, some
with scrambled borders, so the two costs vary separately), then predicted the real
strategies within ~1%. So it captures cause, not just curve-fitting.

## p. 21 · WAVES and SURF
**Key idea:** use the model as the objective. Try a change → model predicts the step time →
keep it if faster → repeat. No GPU runs; ~5 s on a CPU.
- **Start:** longitude slices with equal predicted work.
- **WAVES:** slide each layer's borders separately. Different layers have their work in
  different places, so one shared border can't balance them all.
- **SURF:** then move single nodes across borders. Borders can bend, so it fine-tunes.
- *Why longitude slices?* Each GPU has only two neighbours (small halo), and balancing is
  just sliding a border (easy 1-D search).
- *Is this like Kernighan–Lin / FM?* SURF is in that spirit (local node moves), but it scores
  moves with our step-time model instead of cut size.

## p. 22 · Within 2 ms of the best possible
"Best possible" = every GPU exactly a quarter of every layer's work. WAVES is essentially
there, so smarter partitioning can't gain more for this model. Most of the gain comes from
the first step (balancing work instead of grid nodes).

## p. 23 · The maps
Coordinate Bisection: grid balanced, every mesh level ~10% off. WAVES: all balanced. Note
WAVES's borders are slightly different in each layer: that's the per-layer tuning.

## p. 24 · Three GPUs wait for the fourth
**How to read it:** the orange part is time inside communication. A fast GPU arrives at the
halo exchange early and sits there until the slowest GPU is ready, and the profiler books
that idle time as communication. So it's mostly **waiting, not data transfer**. With WAVES
everyone arrives together.

## p. 25 · The measured result
Same total work and memory; WAVES only spreads them evenly. That's both faster and lets
bigger models fit (p. 30).
- *9% "faster"?* The step is 9% shorter, i.e. ~10% more steps per second.

## p. 26–27 · Against the team's strategies
**How to read it:** each dot is a strategy's step time relative to WAVES; error bar = 95%
confidence. Bars crossing 0 = tie. Strategies ran in alternating rounds, and we compare
within a round, so node-wide slowdowns cancel out.
- Teammates' strategies balance **node counts** (or one layer), not **work**. Nodes have
  different numbers of edges, and layers differ, so counts ≠ work.
- *Why does Coordinate Bisection lose much less at 0.25°?* The grid is 16× larger there, so
  grid layers carry more of the work, and the grid is exactly what it balances. (Likely, not
  verified.)
- *Why not METIS?* Mesh-Anchored Graph Cut is METIS. It minimises cut edges, i.e. the small
  term; it doesn't balance work in every layer.
- *SURF ties at 1°, why keep it?* It gives the best memory balance at 0.25°.

## p. 28 · Memory of the busiest GPU
Out-of-memory happens on the busiest GPU, so that's what matters, not the average. Every
strategy needs the same total; the balanced ones spread it evenly. Memory follows the same
logic as work: whatever gets more nodes/edges stores more activations.

## p. 30 · 5× larger model on 4 GPUs
Memory per GPU shrinks with more GPUs, so wider models fit. Balance matters here too: on 3
GPUs the paper's model fits only with WAVES, because Coordinate Bisection overloads one GPU.

## p. 31 · Fair baseline
Before claiming speed-ups we checked our 1-GPU code isn't slower than the original; it's
faster. So the scaling factors aren't inflated by a slow baseline.

## p. 32 · Scaling of the small model
**Intuition (Amdahl):** compute splits by N, but communication and fixed costs don't. With a
small model there's little compute per GPU, so communication quickly becomes the bottleneck.

## p. 33 · Wider models scale better
Compute grows with width² (matrix multiplies), communication only with width (features per
copied node). Wider → communication is a smaller share → near-ideal scaling.
- *Hidden size 256?* Scaled almost perfectly 3→4 GPUs. We couldn't explain it (ruled out
  imbalance and memory pressure), so we kept it off the slides. Say exactly that.

## p. 34 · 7-step training at 0.25°
**x-step training:** the model forecasts a day, then forecasts the next from its own output,
x times; the loss covers all x. This teaches it to correct its own errors, so long forecasts
don't drift. 7 is the paper's longest (its final training stage).
- **Gradient checkpointing:** store only each step's input, recompute the rest during
  backward. Costs ~⅓ extra compute but memory barely grows with x.
- Caveat: at half the paper's width, fp32 (paper used bf16). We didn't test beyond 7.

## p. 37 · Transformer speed (if asked)
Per edge it does a cheap dot product instead of a small neural network → faster, less memory.
The partition matters less for it (3% vs 10%); we didn't analyse why.

## p. 41 · Limitations (ours to defend)
- **≤4 GPUs, one node:** across nodes communication is much slower, so the traffic term
  would matter more, and slices would get thin (more border per area).
- **Shared nodes:** teammates' jobs could run alongside ours. That's why we interleave and
  compare within rounds: a slowdown hits all strategies equally.

## Other likely questions
- **Does it scale to many GPUs?** Longitude slices get thin with many GPUs (more border per
  area). The approach (model + search) carries over; the slice shape would need to become
  2-D tiles.
- **Does WAVES depend on the hardware?** The model's shape doesn't; its coefficients come from
  a few timed runs, so you'd refit them on new hardware.
- **Does partitioning change the forecasts?** No, identical maths.
- **Why the median of steps, mean of runs?** The median ignores a single hiccup within a run;
  the mean over runs captures real variation, which the CI reports.
- **What's a 95% bootstrap CI?** Resample the rounds many times, recompute the ratio each
  time; the middle 95% is the interval. Paired = a round's times always stay together.

## Not covered (titles)
p. 1 Title · p. 2–3 Introduction · p. 4 Our Hardware · p. 5 Main Benchmarking Setup ·
p. 6–12 Communication (PhysicsNeMo vs point-to-point) · p. 13 Splitting Strategies ·
p. 29 Scaling · p. 35–36 Graph Transformer · p. 38 Both models converge (H64) · p. 39
Similar accuracy · p. 40 Out of GPU time · p. 42–45 Takeaways · p. 46 Thank you
