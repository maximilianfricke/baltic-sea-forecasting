# Handover for the next Claude session

Written 2026-12-19 by the Claude session that wrote the report and most of the benchmarking
material, for a new session on Lassi's laptop (the original PC, its `local_only/` folder and
its Claude memory files stay behind). Read this first, then `docs/report/README.md` and
`docs/report/REVIEW.md`.

## Who and what

- **User:** Lassi (cluster user `lluukkonen`). Team: Max (`mfricke`, Graph Transformer and
  accuracy tooling), Alex (`abertran`; ran the hidden-size-128 accuracy study), Nils
  (`nrottstegge`, Mesh-Anchored Graph Cut, PhysicsNeMo work). Course: Design of Parallel and
  High-Performance Computing (DPHPC), ETH Zürich.
- **Project:** split the Njord ocean forecasting GNN (called `GraphEFM` in the code) across up
  to 4 GTX 1080 Ti GPUs (11 GB each) on the ETH student cluster. Our contributions: the
  graph-parallel implementation (`neural_lam/graph_parallel.py`, two halo backends:
  PhysicsNeMo and our point-to-point), a step-time cost model
  (`neural_lam/graph_viewer/step_model.py`, `costs.py`), and the partitioners WAVES
  (`model_bands`) and SURF (`model_refined`).
- **Repo:** `maximilianfricke/baltic-sea-forecasting`. Main branch `main`. The report lives on
  branch **`lassi-report`** in `docs/report/`.

## Current state (2026-12-19)

- The presentation is done. The deck generator is `benchmarks/presentation.py`, and the
  teammates' 46-page deck is in `docs/report/extras/`. All our deck PRs (#15–#20) are merged.
- **Report:** second version on `lassi-report` (commit `90f772b`). It has **never been
  compiled**: there was no LaTeX on the PC. The page limit is **8** (the template's text says
  6; Lassi confirmed 8). Estimated length 7–7.5 pages.
- No PR has been opened for `lassi-report`. Open one only when Lassi asks.

## Open tasks, in likely order

1. Compile with pdfLaTeX (Overleaf, or a local TeX/Tectonic if Lassi agrees to installing it),
   check the page count and look at every figure in the PDF.
2. Fill in Alex's surname (placeholder `Alex [surname]` in `report.tex`; the username
   `abertran` is not proof of the spelling) and confirm the author order with Lassi.
3. Have Max and Alex check the Graph Transformer paragraphs (architecture and accuracy are
   their work; the hidden-size-64 accuracy numbers exist only on slides 38–39 of the 46-page
   deck, not in `benchmark_results/`).
4. Spell-check; final read.

## How to regenerate figures and numbers

From the repository root, with the project venv: `python docs/report/make_figures.py >
docs/report/facts.txt`. Needs `sample_data/` (the 1° graph) and `benchmark_results/`, both in
git. Set `PREVIEW_DIR=<folder>` to also get PNG previews. `facts.txt` is the checked source
for every number in the report; if you change a number in the text, check it there first.
The script imports `benchmarks/presentation.py`, so changes to that file can change the
numbers: re-run and diff `facts.txt` after pulling main.

## Ground rules (from Lassi; keep them)

- **The cluster account is revocable.** Vet every command. Ask before any write, install or
  job submission on the cluster. No computation on login nodes. Don't read other users'
  directories, even where permissions allow it. `squeue`/`sinfo` are fine. Teammates' jobs may
  run on the same node (nodes can't be chosen; the submit filter drops `--exclude` and
  `--nodelist`), so note co-location when reporting timings. The project may use at most
  4 GPUs. Lassi said **no new experiments** for the report.
- **Git:** never merge a PR; Lassi merges. Commit or push only when asked (Lassi gave explicit
  permission to push to new branches for the report). Never commit `local_only/`. On the old PC
  `gh` was unavailable, so PRs were opened via pre-filled compare URLs in the browser.
- **Attribution line** for commits: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## How Lassi likes the work done

- **Facts first.** Double-check every number against the data. Say when something is by
  elimination, unverified or "read, not run", and never present a guess as a result.
- **Don't oversell.** Lassi rejected presenting the unexplained near-perfect 3→4 GPU scaling
  at hidden size 256 ("I would probably avoid presenting something like that"). Question
  boastful numbers (e.g. the 0.3% memory spread). Be careful with Graph Transformer accuracy:
  one seed per model, so "no sign of an accuracy loss", not "better".
- **Reader context.** Readers know computer science but not this project; define every term
  on first use, one word per meaning, intuition alongside numbers.
- **Practical advice.** When options perform similarly, compare implementation effort and give
  a recommendation.
- **Process.** For slides and figures: show drafts before changing things that were already
  agreed, render and look at the output before calling it done, and don't add notes or
  footnotes Lassi didn't ask for. Keep chat answers concise when Lassi asks for "concise" or
  "quickly"; ask before long tangents.
- **Statistics** follow Hoefler & Belli (SC'15): the run is the unit (median of its timed
  steps), interleaved rounds, ratios of means with 95% percentile bootstrap paired by round,
  Shapiro–Wilk checked (normality rejected for 12 of 22 configurations, so no t-intervals in
  the report).

## Facts and pitfalls worth knowing

- **Terminology in the report** differs from the slides: "node set" (grid or mesh level),
  "level" (mesh only), "edge set", "GNN layer" (one message-passing module on one edge set),
  "pass", "training step", "forecast step", "rollout". The slides say "layer" for node sets.
- **Key results** (all in `facts.txt`): WAVES vs Coordinate Bisection 708 vs 781 ms
  (1.104×, 9.4% shorter step) at 1°, but only +2.2% for CB at 0.25°; step-time model
  out-of-sample error 0.9%; WAVES within 2 ms of a lower bound (692 ms); memory per GPU ≈ a/N + c
  with c = 0.1–0.3 GiB; capacity 64/128/256/320 on 1/2/3/4 GPUs; Graph Transformer 1.61× faster
  with 5.0 vs 7.3 GiB.
- **One-GPU anomaly:** on 1–2 GPUs, models built later in the same process ran slower (cause
  unknown), so those points are fresh launches. On 4 GPUs fresh launches (701.6 ms) agree with
  in-process rounds (702.1 / 713.8 ms).
- **Why our one-GPU code is 14% faster** than the original: edge order (PhysicsNeMo's CSC,
  sorted by receiver, vs the original's effectively random order), inferred by elimination;
  the original was never profiled.
- **Why Coordinate Bisection is unbalanced:** the K-means mesh is weighted by cos(latitude)
  (spread by ocean area), while the lat-lon grid has more points per area near the poles.
  Under CB, each GPU's area share (110/104/102/84%) ≈ mesh share ≈ work share.
- **Accuracy data:** hidden size 128 runs in `benchmark_results/accuracy-h128/` (Transformer
  finished, test RMSE 0.238 vs persistence 0.273; Interaction Network timed out in epoch 18,
  no test). Hidden size 64 results only on the deck's slides 38–39.
- **Windows tooling:** Python writes on the old PC produced CRLF; normalise with
  `sed -i 's/\r$//'` if diffs look odd.

## Where else to look

- `docs/report/README.md`: what's left for the report and the decisions made in its text.
- `docs/report/REVIEW.md`: review of version 1 and the changes in version 2.
- `docs/report/extras/speaker-notes-intuition.md`: intuitive explanations of every
  partitioning and scaling slide, with likely questions.
- `docs/scaling-ml-ocean-forecasting-notes.md`: detailed speaker notes with job numbers.
- `docs/benchmarks.md`: all benchmark results, caveats and reproduce commands.
- `docs/benchmarking-handover.md`: handover written for Alex's accuracy study.
