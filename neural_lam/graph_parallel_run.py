"""
Pipeline to run the original or the graph-parallel Njord (GraphEFM) for
training or forecasting. Launch with torchrun, one process per GPU. Arguments
not listed below are passed to neural_lam.train_model, e.g. --config_path,
--graph, --hidden_dim, --ar_steps_train, --grad_checkpointing, --batch_size,
--num_workers, --epochs. See README "Graph-parallel training and inference".
"""

# Standard library
import argparse
import os
import sys
from unittest import mock

# Third-party
import numpy as np
import torch
import torch.distributed as dist

# Local
from . import graph_parallel, train_model, utils
from .cpu_affinity import SharedCPUs
from .experiment_config import ARCHITECTURES, HALO_BACKENDS, experiment_arguments
from .graph_viewer.graph import load_viewer_graph
from .graph_viewer.partition import STRATEGIES, partition_layers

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
        "--partition",
        default="rcb",
        help=f"One of {list(STRATEGIES)}, or an .npz of owner arrays "
        "[grid, mesh level 0, mesh level 1, ...]",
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


def get_owners(partition, args, size):
    """Rank of every node: [grid, mesh level 0, mesh level 1, ...]."""
    if partition.endswith(".npz"):
        with np.load(partition, allow_pickle=False) as owners:
            if "K" in owners and int(owners["K"]) != size:
                raise ValueError("GPU count differs from the owner file")
            levels = sum(key.startswith("mesh_") for key in owners)
            return [owners["grid"]] + [owners[f"mesh_{i}"] for i in range(levels)]
    layers = load_viewer_graph(args.config_path, args.graph).layers
    return partition_layers([layer.xyz for layer in layers], partition, size)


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
    model, data, args = build(train_argv, run.architecture)
    if run.impl == "parallel":
        model = graph_parallel.distribute(
            model, get_owners(run.partition, args, size), halo_backend=run.halo_backend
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
    for epoch in range(args.epochs):
        for step, batch in enumerate(batches):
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
            if rank == 0:
                print(
                    f"{run.mode} epoch {epoch} step {step}: {loss.item():.6g}"
                )
        scheduler.step()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
