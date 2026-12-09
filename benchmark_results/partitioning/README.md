# Partition benchmark results

Step time, peak memory and the step-time fit for every partitioning strategy, one folder per
configuration and one subfolder per Slurm job (raw per-run metrics and partitions, the sweep
log, `summary.json` and `figures/`). Job script:
[`benchmarks/partitioning/sweep.sbatch`](../../benchmarks/partitioning/sweep.sbatch); summary
and conclusions: [docs/partition-study.md](../../docs/partition-study.md).

| Folder | Configuration |
| --- | --- |
| [`paper-model-1deg-paper-mesh/`](paper-model-1deg-paper-mesh/) | **Baseline.** The paper's model exactly (6 decoder layers; widths 256 / 128 / 128 / 32), 1° data on a mesh built to the paper's sizes (job 10330) |
| [`paper-layers-half-width-025/`](paper-layers-half-width-025/) | The paper's layer counts at half width (128 / 64 / 64 / 16), 0.25° data on the paper's graph (job 10331) |
| [`paper-feasibility/`](paper-feasibility/) | Why those two: the paper's checkpoint loads into main (10311); no width of the paper's model fits at 0.25° (10311, 10318); both configurations above fit (10326). Run from one-off scripts kept on the archive branch below; the logs name the folders they wrote at the time (`paper-config`, `paper-config-fit`) |

Earlier results with a 2-layer model (December 2026) are on
[`archive/partitioning-2-layer-2026-12`](https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partitioning-2-layer-2026-12/benchmark_results/partitioning/2-layer-uniform-width),
and the November study on
[`archive/partition-study-2026-11-30`](https://github.com/maximilianfricke/baltic-sea-forecasting/tree/archive/partition-study-2026-11-30/benchmark_results/partition-comparison).
