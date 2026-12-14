"""Time the first 30 updates of a fresh one-GPU H32 Interaction Network."""

import argparse
import csv
import math
import sys
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from neural_lam.cpu_affinity import SharedCPUs
from neural_lam.graph_parallel_run import _option, _synchronize, build, parse_args
from neural_lam.study_windows import read_windows, study_loaders


def measure(model, loader, device, seed, count, warmup):
    """Use the same seed schedule, transfer and optimizer as graph_parallel_run."""
    if not 0 < warmup < count <= len(loader) or loader.batch_size != 1:
        raise ValueError("Expected one sample per step and enough complete training windows")
    optimizer = model.configure_optimizers()["optimizer"]
    # Truncate the normal seeded shuffle before prefetch. A two-worker loader
    # must not read extra windows while the last measured batches are training.
    loader.batch_sampler.sampler = islice(loader.sampler, count)
    rows = []
    _synchronize(device)
    start = perf_counter()
    iterator = iter(loader)
    for step in range(count):
        # Step 0 includes worker startup. Only unhidden wait is measured.
        if step:
            start = perf_counter()
        batch = next(iterator)
        loaded = perf_counter()
        target_ns = batch[5].item()
        dist.barrier()
        _synchronize(device)
        ready = perf_counter()
        batch = [x.to(device, non_blocking=True) for x in batch]
        torch.manual_seed(seed + step)
        loss = model.training_step(batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        _synchronize(device)
        end = perf_counter()
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError(f"Non-finite training loss at step {step}")
        rows.append(dict(
            step=step, warmup=step < warmup,
            target_date=datetime.fromtimestamp(target_ns // 10**9, timezone.utc).date().isoformat(),
            wait_ms=1000 * (loaded - start), model_ms=1000 * (end - ready),
            total_ms=1000 * (end - start), loss=value,
        ))
        del batch, loss
        if step == 0 or (step + 1) % 5 == 0:
            print(f"LOADER_STEP {step+1}/{count} wait_ms={rows[-1]['wait_ms']:.1f} "
                  f"model_ms={rows[-1]['model_ms']:.1f} total_ms={rows[-1]['total_ms']:.1f}",
                  flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--steps-file", required=True, type=Path)
    options, arguments = parser.parse_known_args(sys.argv[1:])
    run, train = parse_args(arguments)
    if run.impl != "original" or run.architecture != "interaction_network" or run.preload:
        raise ValueError("Use the H32 Interaction Network with live batches")
    config = Path(_option(train, "--config_path")).resolve()
    blocks = read_windows(config.parent / run.windows_file, config)
    pool = SharedCPUs.from_argument(run.shared_cpus)
    pool.restore("before_distributed_init", 0)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        dist.barrier()
        pool.restore("after_first_collective", 0)
        torch.distributions.Distribution.set_default_validate_args(False)
        model, data, args = build(train, run.architecture)
        model = model.to(device).train()
        loader = study_loaders(data, args, blocks)["train"]
        if len(loader) != 132 or run.warmup_steps != 5:
            raise ValueError("The selection estimate requires 132 batches and five warm-up steps")
        pool.restore("before_loop", 0)
        rows = measure(model, loader, device, args.seed, 30, run.warmup_steps)
        with options.steps_file.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
