# Benchmarking handover: setup, methods and the open accuracy comparison

For Alex (and his agent), from Lassi. This covers how the benchmarks in the deck were run,
analysed and turned into slides, and what is still open: the accuracy comparison of the
Graph Transformer against the Interaction Network.

**How sure we are.** Everything in this file about `main` (setup, `benchmarks/`, the
statistics, the slides) is what we built and ran ourselves. Sections marked
**(read, not run)** describe Max's `Transformer` branch from reading its code and docs. We
have not run it, so check those parts with Max before relying on them.

## 1. Where the project stands

The Njord GraphEFM model trains on up to 4 GTX 1080 Ti GPUs with the graph partitioned
across them. A cost model of the training step picks the partition (WAVES), which is the
fastest of the strategies we tried. All speed and memory benchmarks for the deck are done,
with 95% confidence intervals. **The one thing missing is the forecast accuracy of the Graph
Transformer compared with the Interaction Network:** its speed is measured (1.6× faster), but
the deck can't claim it's a usable replacement until its accuracy is shown to be comparable.

## 2. What has been measured

All speed and memory benchmarks for the deck are done (4× GTX 1080 Ti, fp32, 95% CIs):

- partitioning strategies at 1° and 0.25°
- peak memory per GPU for each strategy
- load imbalance, measured with the profiler
- our code against the original on one GPU
- strong scaling over 1–4 GPUs
- the largest model that trains per GPU count
- rollout training at 0.25°
- halo-exchange backends
- the Graph Transformer's speed against the Interaction Network: 1.6× faster with 32% less
  memory. This is what the accuracy comparison should back up.

Results: [benchmarks.md](benchmarks.md). Per-slide explanations: the
[speaker notes](scaling-ml-ocean-forecasting-notes.md). The deck:
[scaling-ml-ocean-forecasting.pdf](scaling-ml-ocean-forecasting.pdf).

## 3. What's missing: Transformer accuracy

Speed is done; accuracy is not. What we'd like, in order of priority:

1. **Several training seeds per model**, at least 3. A single training run can't separate a
   real accuracy difference from run-to-run variation.
2. **A setup closer to the paper's than the runs so far**: the 0.25° graph at hidden size
   128 on 4 GPUs (Max's runs so far use hidden size 64 on 1 GPU; see section 8).
3. **Results per test date**, so the two models can be compared date by date (section 7).
4. **One slide** with the result, after slide 22, and the Graph Transformer takeaways card
   un-greyed if the result supports it (section 6).

The partition doesn't affect accuracy: distributed training computes the same model as one
GPU (float64 check, relative error below 2e-13), so any partition gives the same forecasts
up to fp32 round-off. Using 4 GPUs only matters for fitting the larger model.

## 4. Basic setup on the cluster

1. **Clone and check out `main`** (or `Transformer` for the accuracy runs, section 8):

   ```bash
   git clone https://github.com/maximilianfricke/baltic-sea-forecasting.git
   cd baltic-sea-forecasting
   ```

   On Windows, some result files have long names (about 130 characters inside the repo), so
   cloning into a deeply nested folder fails with "Filename too long". Clone to a short path
   such as `C:\Users\<you>\git\`, or run `git config --global core.longpaths true` first.

2. **Python environment**, once, from the repository root on a login node:

   ```bash
   bash setup_env.sh    # creates /scratch/users/$USER/venvs/njord-pascal
   ```

   It installs the exact versions in `requirements.lock` (PyTorch for CUDA 12.6, PyG,
   PhysicsNeMo). All our Slurm scripts use this path unless you set `PYTHON=...`.

3. **1° data** (~190 MB, with prebuilt graphs), into the path the benchmark scripts expect:

   ```bash
   /scratch/users/$USER/venvs/njord-pascal/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='deinal/njord-sample-data', repo_type='dataset', local_dir='/scratch/users/$USER/njord-data')"
   ```

   The scripts read `/scratch/users/$USER/njord-data/global_ocean_1.yaml` (override with
   `DATA1=...`). The graph `global_cluster_paper_1deg` is built automatically on first use.

4. **0.25° benchmark data:** our 0.25° speed benchmarks used a 30-day subset that Lassi
   built (`/scratch/users/$USER/njord-data-025/configs/analysis_ocean_30d.yaml`). Its
   training, validation and test splits cover the same 30 days, so it's **only for timing,
   not for accuracy**. You don't need it for the accuracy comparison. Ask Lassi if you do.

5. **Accounts and limits:** run `courses` to see your hours. `dphpc` is for 1-GPU jobs,
   `dphpc_4gpu` for jobs with up to 4 GPUs. The cluster allows 1 running and 2 queued jobs
   per user. You can't choose the node (`--exclude`/`--nodelist` are ignored), so jobs may
   share a node with others; each job still gets its own GPUs.

## 5. Running a timing benchmark the way we did

The runner is [`benchmarks/matrix.sbatch`](../benchmarks/matrix.sbatch); its header
documents every option.

1. **Write a case file** in `benchmarks/cases/`. One line per case:

   ```
   # name   gpus res width layers ar batch ckpt backend     epochs strategies
   ci-gt    4    1   256   6      1  1     1    physicsnemo 1      model_bands,rcb
   ```

   - `res`: `1` (1°) or `025` (0.25°). `width`: mesh hidden size; the other widths follow
     the paper's ratios.
   - `strategies`: a comma list of partitions, run in interleaved rounds inside one process;
     or `launcher:STRATEGY` for one fresh process per run; or `original` for the
     unpartitioned single-GPU code.
   - `epochs 1` gives 11 steps per run at 1° (3 warm-up, 8 timed) and 7 at 0.25° (2 warm-up,
     5 timed).

2. **Submit** from the repository root, for example (these are the commands for slides
   21–22 and 18b):

   ```bash
   CASES=benchmarks/cases/ci-transformer.txt REPS=10 GPU_LOG=1 \
     SWEEP_ARGS="--architecture graph_transformer" sbatch --time=00:30:00 benchmarks/matrix.sbatch
   CASES=benchmarks/cases/ci-scaling-w128.txt GPU_LOG=1 sbatch --time=00:35:00 benchmarks/matrix.sbatch
   ```

   - `REPS`: rounds for interleaved cases (we used 10; default 3).
   - `GPU_LOG=1`: logs clocks, temperature and throttling once a second to
     `benchmark_results/gpu-<job>.csv`.
   - 1-GPU jobs: add `--account=dphpc --gpus=1080ti:1 --cpus-per-task=2`.

3. **Results** land in `benchmark_results/<case file name>/<case name>/<job id>/`: one JSON
   per run (step times, peak memory per GPU, allocator counters) and the partition used
   (`.owners.npz`). The job log is `benchmark_results/slurm-<job id>.out`.

4. **Check the job:** `grep -c done benchmark_results/slurm-<job>.out` counts finished
   cases; `grep -ciE "error|traceback"` should be 0.

5. **Copy the results to your machine and commit them**, so others can rebuild the
   figures:

   ```bash
   scp -r <you>@student-cluster.inf.ethz.ch:<repo>/benchmark_results/<study> benchmark_results/
   ```

## 6. Figures and slides

The deck is generated by [`benchmarks/presentation.py`](../benchmarks/presentation.py) from
the committed results.

1. **Local environment** (CPU-only PyTorch is enough):

   ```bash
   uv venv --python 3.12 .venv
   uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
   uv pip install --python .venv/Scripts/python.exe -e .
   ```

   These are the Windows paths; on Linux or macOS use `.venv/bin/python` instead of
   `.venv/Scripts/python.exe`, here and below.

   The deck also needs the 1° sample data in `sample_data/` (same Hugging Face download as in
   section 4, with `local_dir='sample_data'`): it loads the 1° graph for slides 5–12.

2. **Build everything:**

   ```bash
   .venv/Scripts/python.exe -m benchmarks.presentation local_only/figures/presentation-draft
   ```

   This writes a 4K PNG and an SVG per slide into that folder and regenerates
   `docs/scaling-ml-ocean-forecasting.pdf`. The SPCL/ETH header images are not in git, so
   without them the slides render without the top bar; ask Lassi for them if needed.

3. **Adding a slide:** write a function like `s20_transformer_partition` and call it in
   `slides()`. File names set the order (`22b-transformer-accuracy.png` lands after slide
   22); the script checks that slides are saved in sorted order. Useful helpers:
   - `mean_ci(runs)`: mean and 95% t-interval half-width.
   - `ratio_ci(slow, fast, paired=True)`: ratio of means with a 95% bootstrap CI; `slow`
     and `fast` are dicts keyed by the pairing unit (rounds for us, test dates for you).
   - `clean(ax, ...)`, `note(fig, ...)`, `slide(title, subtitle)`: the deck's axis style,
     footnote and slide frame.
4. **Takeaways card:** in `s21_takeaways`, the Graph Transformer card is greyed out through
   `pending = {3}`. Remove the 3 to un-grey it.
5. **Speaker notes:** one section per slide in
   [scaling-ml-ocean-forecasting-notes.md](scaling-ml-ocean-forecasting-notes.md); please
   add one for the accuracy slide.

Style we follow: every axis labelled "Measure [unit]", titles that state the result,
footnotes that give n, what a run is and what the error bars mean.

## 7. Statistical methods

Following Hoefler and Belli, *Scientific Benchmarking of Parallel Computing Systems* (SC 2015).

- **Unit:** one *run*. For timing, a run is one round of an interleaved sweep or one fresh
  launch, and its value is the median of its timed steps (8 after 3 warm-up at 1°, 5 after
  2 at 0.25°).
- **Per configuration:** mean over runs with a 95% t-interval, plus a Shapiro–Wilk
  normality check.
- **Comparisons:** ratio of means with a 95% percentile bootstrap (20,000 resamples, seed 0),
  **paired** when the two configurations share a pairing unit, so shared variation cancels.
  For timing that unit is the round. For accuracy it should be the **test date**: both
  models forecast the same days, and some days are harder for every model.
- **Training seeds are not a pairing unit.** The same seed gives the two architectures
  different initial weights, so seeds stay independent: resample each model's seeds
  separately, and pair only by date.
- **"Comparable" needs a margin fixed in advance.** "No significant difference" (the CI
  includes 1) is not evidence of comparability. Suggested claim: the 95% CI of the
  Transformer / Interaction Network error ratio has its upper end below 1.05 (at most 5%
  worse). Use one primary metric (for example standardized RMSE pooled over all variables,
  one-day forecasts); treat the 27 per-variable ratios as secondary, since one or two will
  look significant by chance.
- **CIs too small to see** are stated in the footnote ("every 95% CI within ±X") instead of
  drawn.

## 8. The accuracy comparison on Max's `Transformer` branch (read, not run)

Max is the expert here; this is our reading of his branch, to help you get started.

**What exists.** The branch adds an accuracy study around the same training code:
- [`docs/njord-200d.md`](https://github.com/maximilianfricke/baltic-sea-forecasting/blob/Transformer/docs/njord-200d.md):
  how to run it.
- `training_scripts/accuracy_200d.sbatch`: trains both architectures one after the other on
  1 GPU (`dphpc`), after a short memory probe, then tests the best epoch.
- `training_scripts/experiments/njord_200d.yaml` and `njord_200d_accuracy.yaml`: the data
  paths and the model (hidden size 64, the paper's layer structure, 1-step forecasts, 20
  epochs, seed 42, `impl: original`, i.e. the unpartitioned code).
- `neural_lam/window_study.py`: writes per run `test_rmse.csv` (RMSE per variable) and
  `test_by_date.csv` (per test date and variable: model RMSE and persistence RMSE, in
  physical and standardized units).
- `training_scripts/summarize_window_study.py`: one table per job (time, memory, best epoch,
  validation loss, overall test RMSE).

**Watch out: "graph_transformer" means different models on the two branches.**
- On `main`, `graph_transformer` is Max's full mesh Transformer (attention plus a
  feed-forward network per node, final LayerNorm). Slides 21–22 measured this one.
- On the `Transformer` branch, `graph_transformer` is still the **old attention-only**
  Transformer. The full one is a separate implementation named `graph_transformer_full`.
- When a YAML doesn't name an architecture, the branch compares the Interaction Network
  with the **old** `graph_transformer` (`comparison_models()` in
  `neural_lam/experiment_config.py`). As far as we can read, `njord_200d_accuracy.yaml`
  names none, so as written it would test the old model. Set
  `model.architecture: graph_transformer_full` in the YAML.
- Ask Max whether the branch's `graph_transformer_full` is exactly the model of `main`'s
  `graph_transformer`. They look the same but are two separate pieces of code; if they
  differ, the accuracy and the speed results describe slightly different models.

**Data.** 200 days of 0.25° analysis data on the paper's `global_cluster_analysis` graph:
132 training windows, 28 validation, 28 test days (July 3–30, 2024). The YAML expects it at
`/scratch/users/$USER/baltic-sea-forecasting-data/njord-025-200d/`:

```
njord-025-200d/
  windows.json                 which days belong to training, validation and test
  source_chunks/configs/       the data: four zarr stores, their YAMLs, the graph
    analysis_ocean.yaml        the config the training reads
```

### Getting the 200-day data

**A. Ask Max (simplest).** His scratch directory isn't readable by other users, so ask him
to copy the `njord-025-200d` folder to you, for example into a shared location or by `scp`
through his own machine. You then have exactly his days and his `windows.json`, including
its file count and byte total, which his code uses to detect an incomplete copy.

**B. Download it from Google Drive yourself.** The 0.25° Njord data is public, in the
Google Drive folder linked in the course's project introduction:
<https://drive.google.com/drive/folders/1ZNF39tO7-spQIKuUrT6VoDZchANr1dh6>. Its
`configs/` folder has the same layout as Max's `source_chunks/configs/`, so we think his
copy comes from there, but we haven't confirmed it. We used the same folder for our 0.25°
speed benchmarks, with the download script below.

1. **Decide which days you need.** Each data store is split by date: training is 2023,
   validation January–June 2024, test July–December 2024. `windows.json` lists date blocks
   per split, and each block must lie inside its split. Easiest: ask Max for just his
   `windows.json`, a small file that he can paste into a message. Otherwise write your own
   in the same format (`neural_lam/study_windows.py` on the `Transformer` branch reads it).
2. **Turn each block's dates into time indices.** The stores are daily, with index 0 =
   2023-01-01 and index 730 = 2024-12-31:

   ```bash
   python3 -c "from datetime import date; print((date(2024,7,3)-date(2023,1,1)).days)"   # 549
   ```

3. **Download**, as a Slurm job rather than on a login node (one block of days per run;
   files already present are skipped, so runs can be repeated or resumed).
   [`training_scripts/drive_mirror.py`](../training_scripts/drive_mirror.py) needs only the
   system `python3`. For each block, with FIRST and LAST its time indices:

   ```bash
   D=/scratch/users/$USER/baltic-sea-forecasting-data/njord-025-200d/source_chunks/configs
   python3 training_scripts/drive_mirror.py --time-range FIRST LAST "$D" \
     file:1doO5EhlmWxi6gerxz5UPjxO4zYSdS8Gy:analysis_ocean.yaml \
     file:1nhBFncYZX1orfcGadd10OvHNi78A28Mi:analysis_ocean_mdp_config.yaml \
     file:1Zv1KN5rnnCEE3bbRk9wS5XF1w4ufThuM:analysis_era5_mdp_config.yaml \
     file:11L1SFqspHdgQtYzdenn7pMQ0IToFwR87:slice_global_ocean_1_4_mdp_config.yaml \
     file:1ShnzbqhGZwwsQmiqvJfwk1q0B-Gj9BCX:slice_global_era5_1_4_mdp_config.yaml \
     folder:1EB9essrZ_HbsTUFdkzcQ-6FNEP_iRWIQ:analysis_ocean_mdp_config.zarr \
     folder:14s6_f6WGLTmzKkKfShjl0jd2OpZ558YK:analysis_era5_mdp_config.zarr \
     folder:1SrLKWvxHovL0pAcO6EmHRa5pbl9ZmIlZ:slice_global_ocean_1_4_mdp_config.zarr \
     folder:1v4lei5T62oG0RE14wxvNgRVtd3xp3n94:slice_global_era5_1_4_mdp_config.zarr \
     folder:1_-LKaFJKhy04Tcw3C-O2g_GuyOOUd498:graphs/global_cluster_analysis
   ```

   `--time-range` applies only to the daily arrays (`state` and `forcing`) of the two
   analysis stores; everything else, including the two small `slice_global` stores that
   hold the normalisation statistics, is downloaded in full. Expect roughly 70 MB per day,
   so about 14 GB for 200 days, well within the 100 GiB scratch quota. The script caps its
   rate and backs off when Drive throttles, so a large download takes a while.
4. **Put `windows.json` at `njord-025-200d/windows.json`.** If it's Max's, delete its
   `file_count` and `bytes` entries: they describe his copy, and a fresh download won't
   match them.
5. **Check that every day arrived.** Without those two entries nothing detects a missing
   day, and a missing zarr chunk reads as fill values without an error. For each block,
   check that `analysis_ocean_mdp_config.zarr/state/`, `.../forcing/` and
   `analysis_era5_mdp_config.zarr/forcing/` contain one file `0.<t>.0` for every index t
   from FIRST to LAST.

We tested `--time-range` on two days of the ERA5 store (indices 576–577, 2024-07-30 and
-31), and confirmed the date-to-index mapping from the store's time coordinate. We have not
run Max's training on data downloaded this way.

### Recommended: run the accuracy measurements on the `Transformer` branch

Start there now; nothing needs to be ported first.

1. Get the 200-day data (above: from Max, or from Google Drive).
2. Set `model.architecture: graph_transformer_full` in the accuracy YAML, and ask Max to
   confirm it's exactly the model of `main`'s `graph_transformer` (see above).
3. Do a short pilot run. If the real runs will use 4 GPUs, make the pilot a 4-GPU run too:
   we have only tested the partitioned code on `main`, and `graph_parallel_run.py` has
   diverged on the branch.
4. Run the full comparison (seeds and hidden size: below).
5. Copy the small result files into `benchmark_results/` on `main` and build the slide there,
   where the slide script and statistics helpers live.

### Later: bring the accuracy tooling to `main`

This should happen sooner or later, ideally by Max, but it doesn't need to block the
measurements:
- **Why:** one codebase, the accuracy tooling becomes reviewed, permanent code, and future
  runs use exactly the model measured on the slides. Until then the branches keep drifting
  apart, which makes the merge harder.
- **Why Max:** merging the branch conflicts in four files: the Transformer model code
  (`graph_layers/__init__.py`, `graph_latent_decoder.py`, `hi_graph_latent_decoder.py`)
  and `graph_parallel_run.py`. The model conflicts need the author to resolve.
- **Smaller version:** bring over only the accuracy pieces (`window_study.py`,
  `study_windows.py`, the 200-day YAMLs, the two accuracy sbatch scripts and the related
  `experiment_config.py` options) and use `main`'s `graph_transformer`. The
  `graph_parallel_run.py` changes then have to be ported by hand.

### What's missing, and how we'd add it

These are **our suggestions from reading the branch**, not from running it. We aren't experts
on Max's code; he may already have a better way for some of them, so check with him.

**1. Several seeds.**
- `accuracy_200d.sbatch` doesn't forward extra arguments. Two ways to change the seed:
  - edit `run.seed` in a copy of the YAML, one copy per seed; or
  - call `run_experiment.sbatch` directly with `--seed N`. The config maps `run.seed` to
    `--seed`, and Max's own memory probe passes extra flags this way, so it looks like it
    should work.
- Give every seed its own result folder (`--study-dir .../accuracy-h128/seed-43`), so runs
  can't overwrite or mix with each other, and note the seed in the folder name.
- At least 3 seeds per model (42, 43, 44). Both models train in the same job, so one job per
  seed gives both models.

**2. Hidden size 128 on 4 GPUs.**
- `impl: original` refuses more than one GPU, so a 4-GPU run needs `--impl parallel` (or
  `auto`).
- After setting `model.architecture: graph_transformer_full` in the YAML, a run would look
  roughly like this (**untested**):

  ```bash
  sbatch --time=06:00:00 training_scripts/run_experiment.sbatch \
    training_scripts/experiments/njord_200d_accuracy.yaml \
    --impl parallel --hidden_dim 128 --hidden_dim_grid 64 --hidden_dim_mesh_nodes 64 \
    --hidden_dim_edge 16 --seed 43 --study-dir /scratch/users/$USER/njord-results/accuracy-h128/seed-43
  ```

- `run_experiment.sbatch` requests 4 GPUs on `dphpc_4gpu` by default. The widths follow the
  paper's ratios, as in our benchmarks. The partition doesn't matter for accuracy; leave the
  YAML's default.
- Ask Max whether the paired test (`paired_test: true`) has run with the partitioned code.

**3. The comparison.** Nothing on the branch compares the two models with a confidence
interval yet. What we'd do, from each run's `test_by_date.csv` (columns `target_date`,
`lead_hours`, `variable`, `model_standardized_rmse`, `persistence_standardized_rmse`, ...):

1. **Fix the claim before looking at results:** one primary metric and a margin. We suggest
   standardized RMSE pooled over all variables, one-day forecasts, and "comparable" meaning
   the upper end of the 95% CI of the Transformer / Interaction Network ratio is below 1.05.
2. **One number per model, seed and test date:** pool the variables as
   `sqrt(mean over variables of model_standardized_rmse²)`. Squares first, because RMSEs
   don't average.
3. **Point estimate:** the ratio of means, mean over all seeds and dates for the Transformer
   divided by the same for the Interaction Network.
4. **95% CI by bootstrap,** 20,000 resamples:
   - resample the test dates with replacement, **the same dates for both models** (pairing);
   - independently, resample each model's seeds with replacement (seeds are not paired
     across models, section 7);
   - recompute the ratio each time; the CI is the 2.5th to 97.5th percentile.
5. **Context:** do the same against persistence (each model / persistence). Both models
   should be clearly below 1, or the comparison between them means little.
6. **Secondary:** the same ratio for a few key variables (sea-surface height, surface
   temperature, surface salinity). Report them as description, or use stricter intervals
   (e.g. 99.8% for 27 variables, Bonferroni), since some will look significant by chance.

A sketch of steps 2–4 (**untested**; the folder layout and case names are assumptions, so
check them against a real run):

```python
import glob, numpy as np, pandas as pd

def per_date(path):
    """Pooled standardized RMSE per test date, one-day forecasts."""
    d = pd.read_csv(path)
    d = d[d.lead_hours == d.lead_hours.min()]
    return d.groupby("target_date").model_standardized_rmse.apply(lambda x: np.sqrt((x**2).mean()))

# runs[model] = DataFrame: rows = test dates, columns = seeds
runs = {m: pd.concat({s: per_date(f) for s, f in files.items()}, axis=1)
        for m, files in {"gt": GT_FILES, "in": IN_FILES}.items()}  # {seed: path} per model

rng = np.random.default_rng(0)
dates = runs["gt"].index.intersection(runs["in"].index)
gt, inn = runs["gt"].loc[dates].to_numpy(), runs["in"].loc[dates].to_numpy()
boot = []
for _ in range(20000):
    d = rng.integers(0, len(dates), len(dates))           # same dates for both models
    sg = rng.integers(0, gt.shape[1], gt.shape[1])        # seeds, separately per model
    si = rng.integers(0, inn.shape[1], inn.shape[1])
    boot.append(gt[d][:, sg].mean() / inn[d][:, si].mean())
print(gt.mean() / inn.mean(), np.percentile(boot, [2.5, 97.5]))
```

**4. The slide.** One slide after slide 22, built on `main` with the deck's style:
- the ratio of the primary metric and of the key variables, each with its 95% CI, as points
  with error bars around a reference line at 1, with the margin (1.05) marked;
- a title that states the result, e.g. "The Graph Transformer forecasts within X% of the
  Interaction Network";
- a footnote with the setup (0.25°, hidden size 128, 1-step training, 20 epochs), n seeds,
  n test dates, and how the CI was computed.
- Un-grey the Transformer takeaways card (section 6) only if the result meets the margin.

**Rough cost** (our measured step time, not including data loading, which Max found slow at
0.25°): hidden size 128 at 0.25° on 4 GPUs takes about 0.7 s per 1-step training step, so
20 epochs of 132 windows is about 30 minutes of training per run, roughly 2–4 GPU-hours with
validation, testing and loading. 2 models × 3 seeds is then roughly 15–25 GPU-hours. **Do one
short pilot first** (Max's probe uses `--window-limit 4 --epochs 1`) to measure the real cost.

## 9. Pitfalls we hit

- **Models rebuilt inside one process run at a different speed on 1 and 2 GPUs** (2 GPUs:
  379 ms for the first run, then 452 ms). That's why our 1- and 2-GPU timings use fresh
  launches (`launcher:STRATEGY`). This affects timing, not accuracy.
- **Jobs drift a little.** Two runs of the same benchmark differed by about 2% for every
  strategy, so we compare within a job, round by round, and pool jobs only with pairing.
- **No computation on login nodes** (cluster rule): only Git, submitting jobs and short
  checks.
- **`argparse` abbreviations:** our scripts set `allow_abbrev=False`, after `--halo-backend`
  was silently read as `--halo-backends`. Misspelt flags fail loudly now; keep it that way.
- **Hidden size 256 from 3 to 4 GPUs** measured 99–100% efficiency, which we can't explain
  yet, so it is not on the slides (details in the speaker notes under slide 18b).

## 10. Likely questions and problems

**My job stays pending.** Check the reason with `squeue -u $USER`. `QOSGrpJobsLimit` means
you already have a job running: the limit is 1 running and 2 queued per user, so it starts
when the other finishes. `Priority` or `Resources` means waiting for a free node.

**My job was killed at 30 minutes.** `run_experiment.sbatch` asks for 30 minutes by default.
Pass a longer limit when submitting: `sbatch --time=06:00:00 training_scripts/run_experiment.sbatch ...`.
Without a limit, `matrix.sbatch` asks for 80 minutes.

**CUDA out of memory at 0.25°.** Hidden size 128 on 4 GPUs peaks at about 7.1 GiB per GPU in
our benchmarks (1-step training, batch 1, gradient checkpointing, out of 11 GiB). If you run
out, check that gradient checkpointing is on and the batch size is 1. Longer rollouts need
more: 7 steps took 8.9 GiB.

**How do I test a setup without spending hours?** (read, not run) Max's memory probe trains
on a few samples for one epoch: `--window-limit 4 --epochs 1 --warmup-steps 1`, with a
separate `--study-dir` so it doesn't mix with real results.

**How many GPU-hours does a job cost?** GPUs × wall time: a 4-GPU job running for 1 hour
uses 4 GPU-hours. `courses` shows what's left per account.

**Where do Max's results end up, and what should I commit?** (read, not run) Under the
YAML's `study_dir`, by default `/scratch/users/$USER/njord-results/...`, one folder per job
and case. Copy the small result files (`test_by_date.csv`, `test_rmse.csv`, `epochs.csv`,
`benchmark.json`, the job log) into the repository under `benchmark_results/<study>/` and
commit them, so the slide can be rebuilt by anyone. Don't commit checkpoints.

**Can I use a teammate's data or results directly?** Not by default: personal scratch
directories aren't readable by other users ("Permission denied"). Ask the owner to copy the
files to you, to point you at the original source, or to make one folder readable. Each user
has a private group, so "readable" means readable by every cluster user, which is fine for a
dataset but not for anything private.

**Which Transformer am I training?** The one the slides measured is Max's full mesh
Transformer: `graph_transformer` on `main` (from `a504061`), `graph_transformer_full` on the
`Transformer` branch. On the branch, plain `graph_transformer` is the old attention-only
version (see section 8). The old version on `main` is at `0e65acb`; don't mix the two.

**Will 1 GPU and 4 GPUs give the same accuracy?** Yes, up to fp32 round-off: the partitioned
code computes the same model. Still, keep all runs you compare in one setup (same GPU count,
hidden size and epochs), so nothing but the architecture and the seed differs.

**The normality check fails for some of my numbers.** That's common with few runs, and
usually has a visible cause (one slow run, two jobs offset). Report it; the bootstrap
intervals don't assume normality, so the paired ratios stay valid.

## 11. Who to ask

- **Max:** the `Transformer` branch, the 200-day data, the accuracy scripts.
- **Lassi:** everything on `main` in this file: benchmarks, statistics, slides.
