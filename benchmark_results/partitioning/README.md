# Partition benchmark results

One folder per model configuration, each with one subfolder per Slurm job. Scripts:
[benchmarks/partitioning/](../../benchmarks/partitioning/); summary and conclusions:
[docs/partition-study.md](../../docs/partition-study.md).

| Folder | Model |
| --- | --- |
| [`2-layer-uniform-width/`](2-layer-uniform-width/) | 2 decoder layers (1 encoder, 1 prior), one width for all hidden representations: the November study's model (December 2026 runs) |

New configurations: set `PROC_LAYERS`, `ENC_LAYERS`, `PRIOR_LAYERS`, `HIDDEN_GRID`,
`HIDDEN_MESH`, `HIDDEN_EDGE` and `MODEL_TAG` when submitting a job; its results then go to
`benchmark_results/partitioning/<MODEL_TAG>/<job>`. Slurm logs go to this folder.
