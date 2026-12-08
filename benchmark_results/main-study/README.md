# Partition and chunking benchmarks on main (December 2026)

Summary and conclusions: [docs/partition-study.md](../../docs/partition-study.md#rerun-on-main-december-2026).
Scripts: [benchmarks/main_study/](../../benchmarks/main_study/). Each job directory holds one
metrics JSON per run (`graph_parallel_run --metrics-json` format: per-step times of the
slowest rank, peak memory per rank, settings) and the owners it used (`.owners.npz`).

| Job | Script | What |
| --- | --- | --- |
| 10140 | `chunk_check.sbatch` | 0.25° forecast on 1 GPU: unchunked vs chunked, hidden 112–256 |
| 10142 | `screen.sbatch` | Screen of `model_bands` vs cost-balanced `lon_bands`; 0.25° forecasts (the 4-GPU one is skewed by data loading, see 10161) |
| 10148 | `measure_025.sbatch` | Cost model of the 0.25° graph (now in `neural_lam/graph_viewer/weights/`) |
| 10150 | `sweep.sbatch` | 11 strategies × 4 runs, 1° icosahedral, hidden 256, 4 GPUs |
| 10153 | `sweep.sbatch` | same, 1° cluster graph |
| 10154 | `sweep.sbatch` | same, 2 GPUs (3 runs) |
| 10155 | `sweep.sbatch` | same, P2P halo exchange (3 runs) |
| 10161 | `e025.sbatch` | 0.25° 4-GPU chunked forecast (barrier-timed); 8 strategies × 2 runs at 0.25°, hidden 64 |
| 10168, 10169 | `sweep.sbatch` | 11 strategies × 3 runs at hidden 64 and 128 |
| 10170 | `analyse_025.sbatch` | Analysis of 10161 on the cluster (needs the 0.25° data) |
| 10201 | `f025.sbatch` | 0.25°: 8 strategies + 7 synthetic partitions × 3 runs of 37 steps; step-time fit on that graph |
| 10220 | `diff025.sbatch` | Do 0.25°-fitted coefficients change the model strategies' partitions? (`model_bands`: no; `model_refined`: 0.9% of grid nodes) |

`summary-025-h64-4gpu-10201.json` uses the 20th percentile of steps (bursts of interference
on that node); the others use means. `summary-*.json`: output of `analyse.py` (per strategy: mean, median, run means, peak memory,
span, traffic; plus the fitted step-time model). `configs.md` and `figures-configs.png`:
all configurations side by side (`configs.py`). `figures-h256-4gpu/`: slides for job 10150
(`figures.py`).
