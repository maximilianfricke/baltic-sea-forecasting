"""Time several partition strategies in one torchrun launch.

Starting a launch (imports, data) takes ~100 s, ~15x the timed steps, so
this reads the data once and then, for every repetition and strategy
(interleaved), rebuilds the model (same seed, so the same weights; a deep
copy would keep closures bound to the original), partitions, distributes and
trains like ``neural_lam.graph_parallel_run``, writing the same metrics JSON
and owners files. Peak memory is reset between strategies.

    torchrun --standalone --nproc_per_node 4 -m benchmarks.main_study.sweep \
        --strategies rcb,lon_bands_cost,model_bands --reps 3 \
        --cost COST.json --out DIR --tag TAG <graph_parallel_run arguments>

Strategy labels: a strategy name, or NAME_cost for NAME with ``--cost``;
model_* strategies always get ``--cost``.
"""

# Standard library
import argparse
import gc
import os
import time

# Third-party
import torch
import torch.distributed as dist

# First-party
from neural_lam import graph_parallel
from neural_lam.graph_parallel_run import (
    _synchronize,
    build,
    get_loader,
    get_owners,
    parse_args,
    write_metrics,
)


def strategy(label, cost):
    if label.startswith("model_"):
        return label, cost
    if label.endswith("_cost"):
        return label[: -len("_cost")], cost
    return label, None


def main():
    sweep = argparse.ArgumentParser(add_help=False)
    sweep.add_argument("--strategies", required=True)
    sweep.add_argument("--reps", type=int, default=3)
    sweep.add_argument("--cost", required=True)
    sweep.add_argument("--out", required=True)
    sweep.add_argument("--tag", required=True)
    options, rest = sweep.parse_known_args()
    run, train_argv = parse_args(rest)
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    rank, size = dist.get_rank(), dist.get_world_size()
    torch.distributions.Distribution.set_default_validate_args(False)
    base, data, args = build(train_argv, run.architecture)
    cpu_batches = list(get_loader(data, args, run.period))
    labels = options.strategies.split(",")
    for rep in range(1, options.reps + 1):
        for label in labels:
            partition, cost = strategy(label, options.cost)
            run.partition, run.partition_cost_model = partition, cost
            run.metrics_json = os.path.join(
                options.out, f"{options.tag}-{label}-rep{rep}.json"
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            owners = get_owners(partition, args, size, cost)
            partition_seconds = time.perf_counter() - start
            start = time.perf_counter()
            model = base if base is not None else build(train_argv, run.architecture)[0]
            base = None
            if rank == 0:
                print(f"model built in {time.perf_counter() - start:.1f} s", flush=True)
            model = graph_parallel.distribute(
                model, owners, halo_backend=run.halo_backend
            )
            model = model.to(device).train()
            optimizer = model.configure_optimizers()["optimizer"]
            batches = [
                [graph_parallel.own_grid(model, x).to(device) for x in b]
                for b in cpu_batches
            ]
            step_seconds = []
            for epoch in range(args.epochs):
                for step, batch in enumerate(batches):
                    _synchronize(device)
                    begin = time.perf_counter()
                    torch.manual_seed(args.seed + epoch * len(batches) + step)
                    loss = model.training_step(batch)
                    loss.backward()
                    graph_parallel.all_reduce_gradients(model)
                    optimizer.step()
                    optimizer.zero_grad()
                    _synchronize(device)
                    step_seconds.append(time.perf_counter() - begin)
            if rank == 0:
                print(f"rep {rep} {label}: last loss {loss.item():.6g}", flush=True)
            write_metrics(
                run, args, size, device, step_seconds, owners, partition_seconds
            )
            del model, optimizer, batches, loss
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
