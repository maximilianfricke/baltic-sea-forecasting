# H32 data loading and 200-day accuracy comparison

From the root of the Transformer checkout on the cluster, submit one job.

```bash
sbatch benchmarks/data_loading/run.sbatch
```

One GTX 1080 Ti and two CPUs on `dphpc` run the five probes and **both full
training runs** sequentially within a shared 24-hour limit. The job uses the
same Python environment as `training_scripts/run_experiment.sbatch`. The data
path comes from [the 200-day preset](../../training_scripts/experiments/njord_200d.yaml).
[The H32 preset](h32.yaml) inherits the one-GPU accuracy settings.

| Probe | Input storage | DataLoader workers |
| --- | --- | ---: |
| A | Network scratch | 0 |
| B | Job-local SSD | 0 |
| C | Network scratch | 1 |
| D | Job-local SSD | 1 |
| E | Job-local SSD | 2 |

The job copies the data into a unique directory under `$TMPDIR` once. It
checks the file count and byte total in `windows.json` at both locations.
The temporary copy is removed at the end. Outputs stay on scratch.

## Measurement and selection

Each probe starts a fresh H32 Interaction Network with seed 42 using the
same 30 shuffled training windows. No validation or test scores enter the
selection. Every successful case must have the same sequence of target dates.

- `wait_ms` measures the time spent waiting for the next batch, including
  iterator creation on the first step. Worker activity can overlap GPU work.
- `model_ms` covers transfer to the GPU through the synchronized optimizer update.
- `total_ms` measures elapsed time from requesting a batch to that update,
  including synchronization. It is the end-to-end step time.

The means and median exclude five warm-up steps. Worker startup recurs each
epoch, so the selection score adds the elapsed time of the first five steps
to 127 times the mean of the remaining 25. The lowest estimated training
time for 132 steps wins. The copy time is reported separately and has
already been paid once for the whole job. Worker teardown, validation and
testing are outside the estimate. These are single trials with normal
filesystem caches, so small timing differences can reflect noise.

A failed probe process is logged and excluded. If none succeed or the
measurements disagree on target dates, training stops. The chosen storage
and worker count apply to all splits of both models. Neither model loads
probe weights or old checkpoints. The Interaction Network and then the
Graph Transformer each train for 20 epochs with batch size 1, AR1,
checkpointing and widths 32/16/16/4. The best validation checkpoint of
each model is tested against persistence on the 28 held-out dates.

## Monitoring and outputs

Replace the example job number with the one printed by Slurm.

```bash
job=12345
tail -n +1 -F "njord-loading-h32-$job.out" |
  grep --line-buffered -E '^LOADER_|^FULL_TRAINING|^Run |^Epoch |^metrics:|^ACCURACY |Tested best|Traceback|Error'
```

Under `/scratch/users/$USER/njord-results/data-loading/job-$job/`, inspect
`summary.csv`, `winner.json`, `training.yaml` and the per-case `steps.csv`
or `failure.txt`. Paths into the temporary directory are job-specific. Rerun
the sbatch script to create a new copy. For the completed accuracy runs use

```bash
python3 training_scripts/summarize_window_study.py "/scratch/users/$USER/njord-results/accuracy-200d/job-$job"
```
