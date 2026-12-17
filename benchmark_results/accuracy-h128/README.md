# 0.25° GraphEFM accuracy study

The Transformer seed 42 run used the `Transformer` branch at commit
`85f2df34549b9495adedf3e39a9f0d9e3d1796fc` with an untracked experiment
configuration. The resolved runner and training arguments are recorded in
[config.json](seed-42/job-16218/graph_transformer_full-physicsnemo-4r/config.json).
The configuration selects `graph_transformer_full`, four GPUs, PhysicsNeMo
halo exchange, RCB partitioning, widths 128/64/64/16, one-day forecasts,
batch size one, FP32, gradient checkpointing and 20 epochs.

The fixed [window manifest](windows.json) contains 200 source days. It was
chosen for this study and yields 132 training, 28 validation and 28 test
windows. The test targets are July 3–30, 2024. The full model's best
validation MSE was 0.0486195 at epoch 20. Its standardized test RMSE was
0.238003, and persistence was 0.272558. These figures are from one seed.

The [per-date scores](seed-42/job-16218/graph_transformer_full-physicsnemo-4r/test_by_date.csv),
[per-variable scores](seed-42/job-16218/graph_transformer_full-physicsnemo-4r/test_rmse.csv),
[epoch history](seed-42/job-16218/graph_transformer_full-physicsnemo-4r/epochs.csv),
[benchmark measurements](seed-42/job-16218/graph_transformer_full-physicsnemo-4r/benchmark.json)
and [job log](seed-42/job-16218/njord-16218.log) preserve the results. The
owners file records the partition.

## Interaction Network seed 42

Job 16544 used the same code commit and matched H128 settings. Slurm stopped
it at the 4-hour-20-minute time limit during epoch 18. Seventeen validation
epochs completed, with the best standardized validation MSE of 0.0512262 at
epoch 17. The Transformer validation MSE at the same epoch was 0.0501811.
These are single-seed results.

The [resolved configuration](seed-42/job-16544/interaction_network-physicsnemo-4r/config.json),
[epoch history](seed-42/job-16544/interaction_network-physicsnemo-4r/epochs.csv),
[benchmark measurements](seed-42/job-16544/interaction_network-physicsnemo-4r/benchmark.json),
partition owners, and [job log](seed-42/job-16544/njord-16544.log) preserve
the completed work. The best checkpoint is retained on scratch at
`/scratch/users/abertran/njord-results/accuracy-h128/seed-42/job-16544/interaction_network-physicsnemo-4r/best.pt`.
The timeout occurred before held-out testing.
