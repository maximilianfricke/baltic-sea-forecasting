"""
Pipeline to run the original or the graph-parallel Njord (GraphEFM) for
training or forecasting. Launch with torchrun, one process per GPU. Arguments
not listed below are passed to neural_lam.train_model, e.g. --config_path,
--graph, --hidden_dim, --ar_steps_train, --grad_checkpointing, --batch_size,
--num_workers, --epochs. See README "Graph-parallel training and inference".
"""

# Standard library
import argparse
import json
import os
import sys
import time
from unittest import mock

# Third-party
import numpy as np
import torch
import torch.distributed as dist

# Local
from . import graph_parallel, known_graphs, train_model, utils
from .cpu_affinity import SharedCPUs
from .experiment_config import ARCHITECTURES, HALO_BACKENDS, experiment_arguments
from .graph_viewer.costs import CostModel, node_weights
from .graph_viewer.graph import load_viewer_graph
from .graph_viewer.partition import (
    STRATEGIES,
    accepts_cost_model,
    partition_layers,
    uses_layer_weights,
)

DAYS = {"d": 1, "w": 7, "m": 30}


def parse_args(argv):
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--experiment", metavar="YAML")
    source, argv = config_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        description=__doc__, parents=[config_parser], allow_abbrev=False
    )
    parser.set_defaults(experiment=source.experiment)
    if source.experiment:
        try:
            argv = experiment_arguments(source.experiment) + argv
        except (OSError, ValueError) as error:
            parser.error(str(error))
    parser.add_argument(
        "--architecture", choices=ARCHITECTURES,
        default="interaction_network",
    )
    parser.add_argument(
        "--halo-backend", choices=HALO_BACKENDS, default="physicsnemo"
    )
    parser.add_argument(
        "--shared-cpus", metavar="IDS",
        help="Comma-separated CPU IDs captured by the Slurm step launcher",
    )
    parser.add_argument(
        "--impl", choices=["original", "parallel", "auto"], default="parallel"
    )
    parser.add_argument(
        "--mode", choices=["train", "forecast"], default="train"
    )
    parser.add_argument(
        "--period",
        default="1w",
        help="Forecast start times from the train split: e.g. 3d, 2w, 1m",
    )
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load all batches of the period onto the device before the loop",
    )
    parser.add_argument(
        "--inference-chunk-rows",
        type=int,
        metavar="ROWS",
        help="Forecast mode: evaluate MLPs and message passing in chunks of "
        "ROWS nodes or edges to cut peak memory (results unchanged)",
    )
    parser.add_argument(
        "--metrics-json",
        metavar="PATH",
        help="Time every step (GPUs synchronised) and write step times, peak "
        "memory and the run settings to PATH; owners go to PATH.owners.npz",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
        help="With --metrics-json: leading steps left out of the summary",
    )
    parser.add_argument(
        "--partition",
        default="rcb",
        help=f"One of {list(STRATEGIES)}, or an .npz of owner arrays "
        "[grid, mesh level 0, mesh level 1, ...]",
    )
    parser.add_argument(
        "--partition-cost-model",
        metavar="JSON",
        help="Graph-viewer cost model: lon_bands and rcb then balance the "
        "modelled load of all layers instead of the grid node count; "
        "model_bands needs one",
    )
    return parser.parse_known_args(argv)


class _Built(BaseException):
    pass


def build(argv, architecture="interaction_network"):
    """Model, datamodule and args, constructed exactly as train_model does."""
    built = {}

    def capture(cls, key):
        return lambda *a, **k: built.setdefault(key, cls(*a, **k))

    def stop(**kwargs):
        built["args"] = kwargs["args"]
        raise _Built

    model_key = ARCHITECTURES[architecture]
    model_class = train_model.MODELS[model_key]
    with (
        mock.patch.dict(
            train_model.MODELS, {model_key: capture(model_class, "model")}
        ),
        mock.patch.object(
            train_model,
            "WeatherDataModule",
            capture(train_model.WeatherDataModule, "data"),
        ),
        mock.patch.object(train_model.utils, "setup_training_logger", stop),
    ):
        try:
            train_model.main(argv + ["--model", model_key])
        except _Built:
            pass
    if "model" not in built:
        raise RuntimeError("train_model could not build the model, see above")
    built["model"].log_dict = lambda *a, **k: None  # no Trainer attached
    return built["model"], built["data"], built["args"]


def get_owners(partition, args, size, cost_model=None):
    """Rank of every node: [grid, mesh level 0, mesh level 1, ...].

    ``cost_model``: optional graph-viewer cost model JSON; ``lon_bands`` and
    ``rcb`` then balance its per-node load over all layers.
    """
    if partition.endswith(".npz"):
        if cost_model:
            raise ValueError("An owner file is not combined with a cost model")
        with np.load(partition, allow_pickle=False) as owners:
            # K: nils-pnemo files; world_size: graph viewer / benchmark files
            count = next((n for n in ("K", "world_size") if n in owners), None)
            if count and int(owners[count]) != size:
                raise ValueError("GPU count differs from the owner file")
            levels = sum(name.startswith("mesh_") for name in owners)
            return [owners["grid"]] + [owners[f"mesh_{i}"] for i in range(levels)]
    if cost_model and not accepts_cost_model(partition):
        raise ValueError(f"{partition} does not use a cost model")
    graph = load_viewer_graph(args.config_path, args.graph)
    weights = model = None
    if cost_model:
        model = CostModel.load(cost_model)
        model.check(graph)
        if uses_layer_weights(partition):
            weights = node_weights(graph, model)
    return partition_layers(
        [layer.xyz for layer in graph.layers],
        partition,
        size,
        layer_weights=weights,
        layer_lon_lat=[layer.lon_lat for layer in graph.layers],
        graph=graph,
        cost_model=model,
    )


def get_loader(data, args, period):
    """Batches of the first `period` of forecast start times."""
    data.setup("fit")
    dataset = data.train_dataset
    days = int(period[:-1]) * DAYS[period[-1]]
    samples = min(len(dataset), days * 24 // dataset.datastore.step_length)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, range(samples)),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        multiprocessing_context=(
            data.multiprocessing_context if args.num_workers else None
        ),
        drop_last=True,  # equal batch size in every step
    )
    if len(loader) == 0:
        raise ValueError(f"{period} gives {samples} samples, < batch size")
    return loader


def _option(argv, name):
    """Last value of `name` in an argument list (as argparse reads it), or None."""
    value = None
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
    return value


def main(argv=None):
    run, train_argv = parse_args(sys.argv[1:] if argv is None else argv)
    pool = SharedCPUs.from_argument(run.shared_cpus)
    if pool:
        pool.restore("before_distributed_init", int(os.environ["RANK"]))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    rank, size = dist.get_rank(), dist.get_world_size()
    if pool:
        dist.barrier()
        pool.restore("after_first_collective", rank)
    if run.impl == "auto":
        run.impl = "original" if size == 1 else "parallel"
    if run.impl == "original" and size > 1:
        raise ValueError("The original implementation runs on one GPU")

    # Argument checks of torch.distributions sync CPU and GPU in every step
    torch.distributions.Distribution.set_default_validate_args(False)
    if rank == 0:  # build a recipe graph (known_graphs) before anyone loads it
        known_graphs.ensure(
            _option(train_argv, "--config_path"), _option(train_argv, "--graph")
        )
    dist.barrier()
    model, data, args = build(train_argv, run.architecture)
    owners = None
    if run.impl == "parallel":
        start = time.perf_counter()
        owners = get_owners(run.partition, args, size, run.partition_cost_model)
        partition_seconds = time.perf_counter() - start
        model = graph_parallel.distribute(
            model, owners, halo_backend=run.halo_backend
        )
    model = model.to(device).train(run.mode == "train")
    optim = model.configure_optimizers()
    optimizer = optim["optimizer"]
    scheduler = optim["lr_scheduler"]["scheduler"]

    def to_device(batch):
        if run.impl == "parallel":  # copy only the owned grid nodes
            batch = [graph_parallel.own_grid(model, x) for x in batch]
        return [x.to(device, non_blocking=True) for x in batch]

    loader = get_loader(data, args, run.period)
    batches = [to_device(b) for b in loader] if run.preload else loader

    if pool:
        pool.restore("before_loop", rank)
    if rank == 0:
        backend = run.halo_backend if run.impl == "parallel" else "none"
        print(
            f"architecture={run.architecture} halo_backend={backend} "
            f"partition={run.partition} ranks={size} config={args.config_path}",
            flush=True,
        )
    step_seconds = []
    for epoch in range(args.epochs):
        for step, batch in enumerate(batches):
            if run.metrics_json:
                # Data loading is not timed: wait for the slowest loader
                dist.barrier()
                _synchronize(device)
                start = time.perf_counter()
            batch = to_device(batch)
            # All ranks need the same (global) batch and random draws
            torch.manual_seed(args.seed + epoch * len(loader) + step)
            if run.mode == "train":
                loss = model.training_step(batch)
                loss.backward()
                if run.impl == "parallel":
                    graph_parallel.all_reduce_gradients(model)
                optimizer.step()
                optimizer.zero_grad()
            else:
                with torch.no_grad(), utils.inference_chunking(
                    run.inference_chunk_rows
                ):
                    forecast, _ = model.unroll_prediction(batch[0], *batch[2:5])
                    if run.impl == "parallel":
                        forecast = graph_parallel.gather_grid(model, forecast)
                loss = forecast.abs().mean()  # only printed, as a sanity value
            if run.metrics_json:
                _synchronize(device)
                step_seconds.append(time.perf_counter() - start)
            if rank == 0:
                print(
                    f"{run.mode} epoch {epoch} step {step}: {loss.item():.6g}"
                )
        scheduler.step()
    if run.metrics_json:
        write_metrics(
            run, args, size, device, step_seconds, owners,
            partition_seconds if owners is not None else 0.0,
        )
    dist.destroy_process_group()


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_metrics(run, args, size, device, step_seconds, owners, partition_s):
    """Step times (slowest rank per step) and peak memory of every rank."""
    times = torch.tensor(step_seconds, dtype=torch.float64, device=device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    peak = torch.tensor(
        [
            torch.cuda.max_memory_allocated(device) / 2**30
            if device.type == "cuda"
            else 0.0
        ],
        dtype=torch.float64,
        device=device,
    )
    peaks = [torch.zeros_like(peak) for _ in range(dist.get_world_size())]
    dist.all_gather(peaks, peak)
    # Caching-allocator counters over the whole run: retries (frees cached blocks
    # and tries again, synchronising the GPU) show memory pressure near the limit.
    alloc_keys = ("num_alloc_retries", "num_device_alloc", "num_device_free")
    stats = torch.cuda.memory_stats(device) if device.type == "cuda" else {}
    alloc = torch.tensor(
        [float(stats.get(key, -1)) for key in alloc_keys]
        + [stats.get("reserved_bytes.all.peak", 0) / 2**30],
        dtype=torch.float64,
        device=device,
    )
    allocs = [torch.zeros_like(alloc) for _ in range(dist.get_world_size())]
    dist.all_gather(allocs, alloc)
    if dist.get_rank() != 0:
        return
    step_ms = (times * 1e3).tolist()
    measured = step_ms[run.warmup_steps:]
    summary = {
        "mean_ms": float(np.mean(measured)) if measured else None,
        "median_ms": float(np.median(measured)) if measured else None,
        "measured_steps": len(measured),
        "peak_gib_per_rank": [float(p.item()) for p in peaks],
        "reserved_peak_gib_per_rank": [float(a[-1].item()) for a in allocs],
        **{
            f"{key}_per_rank": [int(a[i].item()) for a in allocs]
            for i, key in enumerate(alloc_keys)
        },
    }
    record = {
        "mode": run.mode,
        "impl": run.impl,
        "architecture": run.architecture,
        "halo_backend": run.halo_backend if run.impl == "parallel" else None,
        "partition": run.partition,
        "partition_cost_model": run.partition_cost_model,
        "partition_seconds": partition_s,
        "inference_chunk_rows": run.inference_chunk_rows,
        "ranks": size,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "config_path": args.config_path,
        "graph": args.graph,
        "hidden_dim": args.hidden_dim,
        "batch_size": args.batch_size,
        "ar_steps_train": args.ar_steps_train,
        "grad_checkpointing": args.grad_checkpointing,
        "warmup_steps": run.warmup_steps,
        "step_ms": step_ms,
        **summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(run.metrics_json)), exist_ok=True)
    with open(run.metrics_json, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    if owners is not None:
        np.savez_compressed(
            run.metrics_json + ".owners.npz",
            world_size=size,
            grid=np.asarray(owners[0], dtype=np.int16),
            **{
                f"mesh_{i}": np.asarray(o, dtype=np.int16)
                for i, o in enumerate(owners[1:])
            },
        )
    print(
        f"metrics: {summary['measured_steps']} steps, mean "
        f"{summary['mean_ms']:.1f} ms, median {summary['median_ms']:.1f} ms, "
        f"peak {max(summary['peak_gib_per_rank']):.2f} GiB -> "
        f"{run.metrics_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
