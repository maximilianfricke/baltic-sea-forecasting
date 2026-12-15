"""Time several partition strategies in one torchrun launch.

Starting a launch (imports, data) takes ~100 s, ~15x the timed steps, so
this reads the data once and then, for every repetition and strategy
(interleaved), rebuilds the model (same seed, so the same weights; a deep
copy would keep closures bound to the original), partitions, distributes and
trains like ``neural_lam.graph_parallel_run``, writing the same metrics JSON
and owners files. Peak memory is reset between strategies.

    torchrun --standalone --nproc_per_node 4 -m benchmarks.partitioning.sweep \
        --strategies rcb,lon_bands_cost,model_bands --reps 3 \
        --cost COST.json --out DIR --tag TAG <graph_parallel_run arguments>

Strategy labels: a strategy name, or NAME_cost for NAME with ``--cost``;
model_* strategies always get ``--cost``.
"""

# Standard library
import argparse
import gc
import json
import os
import random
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


def strategy(label, cost, variants):
    """(partition, cost model) of a label: NAME, NAME_cost, NAME+VARIANT
    (cost model VARIANT from --cost-variant) or the path of an owner file."""
    if label.endswith(".npz"):
        return label, None
    if "+" in label:
        name, variant = label.split("+", 1)
        return name, variants[variant]
    if label.startswith("model_"):
        return label, cost
    if label.endswith("_cost"):
        return label[: -len("_cost")], cost
    return label, None


def file_label(label):
    """Label as used in result file names."""
    return os.path.basename(label)[:-4] if label.endswith(".npz") else label


def main():
    # allow_abbrev=False: the training flag --halo-backend must not be read as
    # an abbreviation of --halo-backends
    sweep = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    sweep.add_argument("--strategies", required=True)
    sweep.add_argument("--reps", type=int, default=3)
    sweep.add_argument("--cost", required=True)
    sweep.add_argument("--out", required=True)
    sweep.add_argument("--tag", required=True)
    sweep.add_argument(
        "--cost-variant", action="append", default=[], metavar="NAME=JSON",
        help="Cost model used by labels NAME+VARIANT",
    )
    sweep.add_argument(
        "--shuffle", action="store_true",
        help="Run the strategies in a different (seeded) order every round",
    )
    sweep.add_argument(
        "--halo-backends", metavar="LIST",
        help="Comma list of halo backends: every strategy runs with each, "
        "interleaved in the same rounds (result files NAME@BACKEND); default: "
        "--halo-backend only",
    )
    sweep.add_argument(
        "--phases", action="store_true",
        help="Also time forward, backward, gradient all-reduce and optimizer "
        "step separately (GPUs synchronised between them); written to "
        "<metrics>.phases.json",
    )
    sweep.add_argument(
        "--profile-steps", type=int, default=0, metavar="N",
        help="Profile N steps after warm-up of every first-round run and write "
        "GPU kernel time by category to <metrics>.profile.json",
    )
    sweep.add_argument(
        "--profile-all-rounds", action="store_true",
        help="With --profile-steps: profile every round, not only the first "
        "(one profile per run, for confidence intervals)",
    )
    options, rest = sweep.parse_known_args()
    os.makedirs(options.out, exist_ok=True)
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
    backends = (options.halo_backends.split(",") if options.halo_backends
                else [run.halo_backend])
    labels = [(label, backend) for label in options.strategies.split(",")
              for backend in backends]
    variants = dict(v.split("=", 1) for v in options.cost_variant)
    cache = {}  # label -> (owners, seconds): partitions are deterministic
    for rep in range(1, options.reps + 1):
        order = list(labels)
        if options.shuffle:  # same seed on every rank, so the same order
            random.Random(rep).shuffle(order)
        for label, backend in order:
            partition, cost = strategy(label, options.cost, variants)
            run.partition, run.partition_cost_model = partition, cost
            run.halo_backend = backend
            name = file_label(label) + (f"@{backend}" if len(backends) > 1 else "")
            run.metrics_json = os.path.join(
                options.out, f"{options.tag}-{name}-rep{rep}.json"
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            if label not in cache:
                start = time.perf_counter()
                owners = get_owners(partition, args, size, cost)
                cache[label] = owners, time.perf_counter() - start
            owners, partition_seconds = cache[label]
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
            phases = {k: [] for k in ("forward", "backward", "gradient_all_reduce", "optimizer")}
            profiler, profiled = None, 0
            for epoch in range(args.epochs):
                for step, batch in enumerate(batches):
                    index = epoch * len(batches) + step
                    if (options.profile_steps and profiler is None
                            and (rep == 1 or options.profile_all_rounds)
                            and index == run.warmup_steps):
                        profiler = torch.profiler.profile(activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA])
                        profiler.__enter__()
                    _synchronize(device)
                    begin = mark = time.perf_counter()

                    def lap(name):
                        nonlocal mark
                        if options.phases:
                            _synchronize(device)
                            now = time.perf_counter()
                            phases[name].append(now - mark)
                            mark = now

                    torch.manual_seed(args.seed + index)
                    loss = model.training_step(batch)
                    lap("forward")
                    loss.backward()
                    lap("backward")
                    graph_parallel.all_reduce_gradients(model)
                    lap("gradient_all_reduce")
                    optimizer.step()
                    optimizer.zero_grad()
                    lap("optimizer")
                    _synchronize(device)
                    step_seconds.append(time.perf_counter() - begin)
                    if profiler is not None and profiled < options.profile_steps:
                        profiled += 1
                        if profiled == options.profile_steps:
                            profiler.__exit__(None, None, None)
                            write_profile(profiler, run.metrics_json, profiled, rank)
            if rank == 0:
                print(f"rep {rep} {name}: last loss {loss.item():.6g}", flush=True)
            write_metrics(
                run, args, size, device, step_seconds, owners, partition_seconds
            )
            if options.phases:
                write_phases(phases, run, device)
            del model, optimizer, batches, loss
    dist.destroy_process_group()


def write_phases(phases, run, device):
    """Per-phase times of the slowest GPU, every step, in ms."""
    out = {}
    for name, seconds in phases.items():
        t = torch.tensor(seconds, dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        out[name] = (t * 1e3).tolist()
    if dist.get_rank() == 0:
        out["warmup_steps"] = run.warmup_steps
        with open(run.metrics_json + ".phases.json", "w", encoding="utf-8") as f:
            json.dump(out, f)


def write_profile(profiler, metrics_json, steps, rank):
    """GPU kernel time per step by category, from one rank's profile."""
    totals = {"communication (NCCL, incl. waiting)": 0.0,
              "matrix multiply": 0.0, "other kernels": 0.0}
    for event in profiler.key_averages():
        us = getattr(event, "device_time_total", None)
        if us is None:
            us = getattr(event, "cuda_time_total", 0.0)
        if not us or event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        name = event.key.lower()
        if "nccl" in name:
            totals["communication (NCCL, incl. waiting)"] += us
        elif "gemm" in name or "cutlass" in name or "matmul" in name:
            totals["matrix multiply"] += us
        else:
            totals["other kernels"] += us
    out = {k: v / 1e3 / steps for k, v in totals.items()}
    out["steps"] = steps
    with open(f"{metrics_json}.profile-rank{rank}.json", "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
