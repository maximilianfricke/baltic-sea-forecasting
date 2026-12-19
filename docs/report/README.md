# Project report: working notes

Context for finishing the report away from the cluster PC. Written 2026-12-19.

## What's here

| File | What it is |
|---|---|
| `report.tex` | The report, second version (Püschel's `spconf` template, two columns, US letter; page limit 8). |
| `REVIEW.md` | Co-author and reviewer review of the first version, and what changed because of it. |
| `refs.bib`, `spconf.sty`, `IEEEbib.bst` | Bibliography and template files. |
| `fig-*.pdf` | The six figures (vector, one column wide), including the ownership/halo schematic `fig-halo.pdf`. |
| `make_figures.py` | Regenerates the figures and prints every number the text cites. Run from the repository root: `python docs/report/make_figures.py > docs/report/facts.txt`. It reuses the loaders and statistics of `benchmarks/presentation.py`, so the numbers match the slides. Needs `sample_data/` (the 1° graph) and `benchmark_results/`, both in the repository. |
| `facts.txt` | Output of `make_figures.py`: the checked source for every number in the report. |
| `extras/speaker-notes-intuition.md` | The intuitive speaker notes for the partitioning slides (page numbers refer to the 46-page updated deck). |
| `extras/scaling-ml-ocean-forecasting-updated.pdf` | The 46-page deck these notes refer to. |

## Compiling

The report has **not been compiled yet**: there was no LaTeX installation on the PC. The
figures are PDF, so use `pdflatex` (not `latex` + `dvips` as the template's README says):

```
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

Easiest: upload this folder to Overleaf (compiler: pdfLaTeX). Packages used: `spconf`,
`amsmath`, `amssymb`, `graphicx`, `booktabs`, `url`.

## To do before submitting

1. **Page count (limit: 8).** Not verified, because nothing has been compiled. The second
   version has about 5,500 words of text, six one-column figures, one one-column table and one
   full-width table; the estimate is 7–7.5 pages. If it runs over, the easiest cuts are the
   "Which halo exchange?" paragraph and the Graph Transformer speed paragraph's architecture
   details. If it runs short, the hidden-size-256 scaling result could go back in (see below).
2. **Authors.** Alex's surname is a placeholder (`Alex [surname]`; his cluster username is
   `abertran`, but check the spelling with him), and the author order is a guess.
3. **Look at the compiled figures.** They were checked as PNG previews only. Figure 2's legend
   sits above the plot; Figure 5's memory panel labels curves directly (H64/H128/H256).
4. **Ask Max and Alex to read the Graph Transformer paragraphs** (end of Section 4): the
   architecture description and the accuracy results are theirs, and the hidden-size-64
   comparison (Apple M4 Pro, 40 epochs) is only on slides 38–39 of the deck, not in
   `benchmark_results/`. The hidden-size-128 runs are in `benchmark_results/accuracy-h128/`.
5. Spell-check (the guidance asks for it) and read it once on paper.

## Decisions made in the text, and why

- **Terminology.** "Node set" = grid or one mesh level; "level" only for the mesh; "edge set";
  "GNN layer" = one application of a message-passing module to one edge set; "training step";
  "hidden size" = width of the mesh message passing. The slides say "layer" for node sets; the
  report deliberately doesn't, because "layer" also means a GNN layer.
- **Confidence intervals are bootstrap, not t-intervals** (the slides used t-intervals for
  single configurations). Shapiro–Wilk rejects normality for 12 of 22 configurations, mostly
  because two pooled jobs differ by 1–2%, so the report follows Hoefler & Belli rule 6. The
  numbers barely change; comparisons were bootstrap all along.
- **Why our code is faster on one GPU.** Not explained anywhere before; worked out from the
  code. On one GPU both versions run the same modules; the difference is edge order.
  PhysicsNeMo builds a CSC layout (edges sorted by receiver), while the original lists mesh
  edges in effectively random receiver order (median gap 7,453 node ids between consecutive
  edges at mesh level 0; checked from `sample_data/graphs/global_cluster_paper_1deg`). Our
  one-GPU profile shows 254 ms of matrix multiplies against 473 ms of other (gather, scatter,
  element-wise) kernels, so memory locality matters. **This is by elimination: the original was
  never profiled.** One profiled run of the original (`--impl original` with the profiler on)
  would confirm it, if there's ever GPU time.
- **Why Coordinate Bisection is unbalanced, with numbers.** The K-means mesh is weighted by
  cos(latitude), so mesh nodes follow ocean area; the lat-lon grid has more points per area
  near the poles. Under Coordinate Bisection each GPU's share of ocean area (110/104/102/84%)
  matches its share of mesh nodes (109/104/103/84%) and modelled work (110/103/103/84%); GPU 4
  covers the most high-latitude ocean (mean |latitude| 49°). Computed for the report; not on
  the slides.
- **Memory scaling 1 → 4 GPUs (new).** Busiest-GPU peak fits a/N + c to within 0.02 GiB, with
  c = 0.08 / 0.21 / 0.31 GiB at hidden sizes 64 / 128 / 256 and a ≈ 7.3 / 14.1 / 28.1 GiB
  (doubles with width). The text says c is *consistent with* replicated weights, gradients and
  optimiser state; we did not count parameters to prove it.
- **Practical recommendation.** WAVES where a cost model exists, Per-Layer Quadrants otherwise;
  Equal-Load Slices gets most of the gain cheaply. The claim that equal-load slices are ~1%
  slower comes from the earlier job 10330 (3 runs per strategy, not the CI-quality runs).
  The remark that minimising span alone would "very likely" give nearly the same partition is
  reasoning (traffic < 0.3% of the step), not a measurement.
- **Left out on purpose:** the hidden-size-256 near-perfect 3→4 GPU scaling (unexplained; you
  decided not to present it). The speaker notes and `docs/scaling-ml-ocean-forecasting-notes.md`
  have the details if a reviewer asks.
- **Graph Transformer accuracy** is worded as "no sign of an accuracy loss", not as an
  improvement: one seed per model, 1–2% differences, and at hidden size 128 the Interaction
  Network timed out before testing.

## Where things live

- All benchmark data: `benchmark_results/` (one folder per study; job numbers in
  `docs/benchmarks.md` and `docs/scaling-ml-ocean-forecasting-notes.md`).
- Deck generator: `benchmarks/presentation.py`; speaker notes for the original 27-slide deck:
  `docs/scaling-ml-ocean-forecasting-notes.md`.
- Handover for the accuracy study: `docs/benchmarking-handover.md`.
- Not in git (stayed on the PC in `local_only/`): the course PDFs (report guidance,
  Hoefler & Belli, Njord paper `2605.15470v3`, mesh-construction note) and the cluster rules.
  The Njord paper is arXiv 2605.15470; Hoefler & Belli is SC'15.
