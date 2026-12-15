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
from pathlib import Path
from unittest import mock

# Third-party
import numpy as np
import torch
import torch.distributed as dist

# Local
from . import graph_parallel, known_graphs, train_model, utils
from .cpu_affinity import SharedCPUs
from .experiment_config import ARCHITECTURES, HALO_BACKENDS, experiment_arguments
from .study_windows import read_windows
from .window_study import WindowStudy, case_directory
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
        "--windows-file", help="Manifest of complete daily blocks for train, val and test"
    )
    parser.add_argument(
        "--study-dir", help="Output root for windowed training and benchmarks"
    )
    parser.add_argument(
        "--window-limit", type=int, help="Smoke test: use the first N legal samples per split"
    )
    parser.add_argument(
        "--paired-test", action="store_true",
        help="Score persistence and the forecast on each held-out date of the window study",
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


def checkpoint_model_key(architecture, state_dict=None):
    """Select the original decoder layout before constructing the optimizer."""
    key = ARCHITECTURES[architecture]
    if architecture == "graph_transformer_full" and state_dict is not None:
        prefix = "decoder.post_mesh_proj."
        projection = {name[len(prefix):] for name in state_dict if name.startswith(prefix)}
        # Earlier models used SiLU -> Linear. A normalized projection has
        # parameters at indices 0 and 2. Keep strict loading for every layout.
        if projection == {"1.weight", "1.bias"}:
            return "graph_transformer_full_legacy"
    return key


def build(argv, architecture="interaction_network", *, checkpoint_state=None):
    """Model, datamodule and args, constructed exactly as train_model does."""
    built = {}

    def capture(cls, key):
        return lambda *a, **k: built.setdefault(key, cls(*a, **k))

    def stop(**kwargs):
        built["args"] = kwargs["args"]
        raise _Built

    model_key = checkpoint_model_key(architecture, checkpoint_state)
    if model_key == "graph_transformer_full_legacy":
        print("Restoring the original full transformer without final mesh LayerNorm.")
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
    try:
        execute(run, train_argv)
    except torch.cuda.OutOfMemoryError as error:
        if run.windows_file and run.study_dir and dist.is_initialized():
            directory = case_directory(run)
            directory.mkdir(parents=True, exist_ok=True)
            rank = dist.get_rank()
            (directory / f"oom-rank-{rank}.json").write_text(json.dumps({
                "status": "cuda_oom", "rank": rank, "error": str(error),
            }, indent=2))
        raise


def execute(run, train_argv):
    if bool(run.windows_file) != bool(run.study_dir):
        raise ValueError("Set data.windows_file and run.study_dir together")
    if run.paired_test and not run.windows_file:
        raise ValueError("--paired-test requires a window study")
    if run.window_limit is not None and (not run.windows_file or run.window_limit < 1):
        raise ValueError("--window-limit needs a window study and a positive sample count")
    if run.windows_file and (run.mode != "train" or run.preload or run.metrics_json):
        raise ValueError("Windowed training requires train mode, live batches and its own metrics output")
    blocks = None
    if run.windows_file:
        config = Path(_option(train_argv, "--config_path")).resolve()
        run.windows_file = str((config.parent / run.windows_file).resolve())
        blocks = read_windows(run.windows_file, config)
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

    study = WindowStudy(run, args, data, device, blocks) if blocks is not None else None
    if study:
        loader = study.loaders["train"]
        run.metrics_json = str(study.directory / "benchmark.json")
    else:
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
        if study:
            dist.barrier()
            epoch_start = time.perf_counter()
            epoch_loss = 0.0
            epoch_samples = 0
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
                profile = study and len(step_seconds) >= run.warmup_steps
                if profile:
                    study.peaks.reset()
                loss = model.training_step(batch)
                if profile:
                    study.peaks.finish("forward")
                    study.peaks.reset()
                loss.backward()
                if run.impl == "parallel":
                    graph_parallel.all_reduce_gradients(model)
                if profile:
                    study.peaks.finish("backward")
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
            if study:
                value = loss.detach().item()
                if not np.isfinite(value):
                    raise ValueError(f"Non-finite training loss at epoch {epoch}, step {step}")
                epoch_loss += value * batch[0].size(0)
                epoch_samples += batch[0].size(0)
            # Live batches can be large; release GPU tensors before reading the next one.
            del batch, loss
        scheduler.step()
        if study:
            duration = torch.tensor(time.perf_counter() - epoch_start, device=device)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            study.validate(model, to_device, epoch + 1, epoch_loss / epoch_samples, duration.item())
            write_metrics(
                run, args, size, device, step_seconds, owners if epoch == 0 else None,
                partition_seconds if owners is not None else 0.0, peaks=study.peaks,
            )
    if run.metrics_json and not study:
        write_metrics(
            run, args, size, device, step_seconds, owners,
            partition_seconds if owners is not None else 0.0,
        )
    if study:
        study.test_best(model, to_device)
    dist.destroy_process_group()


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_metrics(run, args, size, device, step_seconds, owners, partition_s, peaks=None):
    """Step times (slowest rank per step) and peak memory of every rank."""
    times = torch.tensor(step_seconds, dtype=torch.float64, device=device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    peak = torch.tensor(
        [
            max(torch.cuda.max_memory_allocated(device), peaks.overall if peaks else 0) / 2**30
            if device.type == "cuda"
            else 0.0
        ],
        dtype=torch.float64,
        device=device,
    )
    rank_peaks = [torch.zeros_like(peak) for _ in range(size)]
    dist.all_gather(rank_peaks, peak)
    phases = [None] * size
    if peaks:
        dist.all_gather_object(phases, peaks.record())
    if dist.get_rank() != 0:
        return
    step_ms = (times * 1e3).tolist()
    measured = step_ms[run.warmup_steps:]
    summary = {
        "mean_ms": float(np.mean(measured)) if measured else None,
        "median_ms": float(np.median(measured)) if measured else None,
        "measured_steps": len(measured),
        "peak_gib_per_rank": [float(p.item()) for p in rank_peaks],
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
    if peaks:
        record["training_phase_peaks"] = phases
        if len(measured) >= 20:
            record["first_20_measured_mean_ms"] = float(np.mean(measured[:20]))
    os.makedirs(os.path.dirname(os.path.abspath(run.metrics_json)), exist_ok=True)
    target = Path(run.metrics_json)
    staging = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with staging.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    staging.replace(target)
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
    if measured:
        print(
            f"metrics: {len(measured)} steps, mean {summary['mean_ms']:.1f} ms, "
            f"median {summary['median_ms']:.1f} ms, peak "
            f"{max(summary['peak_gib_per_rank']):.2f} GiB -> {run.metrics_json}",
            flush=True,
        )


if __name__ == "__main__":
    main()
