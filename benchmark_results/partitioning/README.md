# Partition benchmark results

One folder per model configuration, each with one subfolder per Slurm job. Scripts:
[benchmarks/partitioning/](../../benchmarks/partitioning/); summary and conclusions:
[docs/partition-study.md](../../docs/partition-study.md).

| Folder | Model |
| --- | --- |
| [`2-layer-uniform-width/`](2-layer-uniform-width/) | 2 decoder layers (1 encoder, 1 prior), one width for all hidden representations: the November study's model (December 2026 runs) |
| [`paper-model-1deg-paper-mesh/`](paper-model-1deg-paper-mesh/) | The paper's model exactly (6 decoder layers; widths 256 / 128 / 128 / 32), 1° data on a mesh built to the paper's sizes (job 10330) |
| [`paper-layers-half-width-025/`](paper-layers-half-width-025/) | The paper's layer counts at half width (128 / 64 / 64 / 16), 0.25° data on the paper's graph (job 10331) |
| [`paper-config/`](paper-config/), [`paper-config-fit/`](paper-config-fit/) | Checks behind those two: the paper's checkpoint loads into main (10311), which widths fit in memory at 0.25° (10311, 10318: none of the paper's) and the two that do (10326) |

New configurations: set `PROC_LAYERS`, `ENC_LAYERS`, `PRIOR_LAYERS`, `HIDDEN_GRID`,
`HIDDEN_MESH`, `HIDDEN_EDGE` and `MODEL_TAG` when submitting a job; its results then go to
`benchmark_results/partitioning/<MODEL_TAG>/<job>`. Slurm logs go to this folder.
