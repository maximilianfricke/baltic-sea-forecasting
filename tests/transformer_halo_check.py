"""Compare a trained January 1° transformer on the full graph and two partitions."""

import argparse
import os
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path

import torch
import torch.distributed as dist

from neural_lam import graph_parallel, known_graphs
from neural_lam.cpu_affinity import SharedCPUs
from neural_lam.graph_parallel_run import _option, build, get_owners, parse_args
from neural_lam.models.graph_layers.graph_transformer_full import FullMeshTransformer
from neural_lam.study_windows import read_windows, study_loaders
from tests.graph_parallel_check import TOLERANCE, run

CASES = ("reference", "physicsnemo", "p2p")
PRESET = "training_scripts/experiments/transformer_full_1deg_check.yaml"


def prepare(case, size, device, overrides, checkpoint=None):
    options, model_args = parse_args(["--experiment", PRESET, *overrides])
    rank = dist.get_rank()
    parallel = case != "reference"
    if dist.get_world_size() != size or (size == 1) == parallel:
        raise ValueError(f"Invalid world size {dist.get_world_size()} for {case}, expected {size}")
    pool = SharedCPUs.from_argument(options.shared_cpus)
    dist.barrier()
    if pool:
        pool.restore("after_first_collective", rank)

    # The reference runs first, so a missing recipe graph is generated once.
    if not parallel:
        known_graphs.ensure(_option(model_args, "--config_path"), _option(model_args, "--graph"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    model, data, args = build(
        model_args, options.architecture,
        checkpoint_state=state["state_dict"] if state is not None else None,
    )
    initialization = f"seed={args.seed}"
    if state is not None:
        model.load_state_dict(state["state_dict"], strict=True)
        initialization = f"checkpoint_epoch={state['epoch']}"
        del state
    if not any(isinstance(layer, FullMeshTransformer) for layer in model.modules()):
        raise ValueError("Expected the full mesh transformer")
    final_norm = isinstance(model.decoder.post_mesh_proj[0], torch.nn.LayerNorm)
    if checkpoint is None and not final_norm:
        raise ValueError("Fresh transformer halo checks require the final decoder mesh LayerNorm")
    blocks = read_windows(options.windows_file, args.config_path)
    loaders = study_loaders(data, args, blocks)
    if len(loaders["test"]) != 6:
        raise ValueError("Expected all six January 1° test windows")
    if parallel:
        owners = get_owners(options.partition, args, size)
        edges = graph_parallel._levels(model.m2g_edge_index)[0].cpu().numpy()
        crossing = int((owners[1][edges[0]] != owners[0][edges[1]]).sum())
        if crossing == 0:
            raise ValueError("The partition did not exercise a mesh-to-grid halo")
        model = graph_parallel.distribute(model, owners, halo_backend=case)
    else:
        crossing = 0
    if rank == 0:
        print(f"HALO_CASE case={case} ranks={size} device={device} "
              f"architecture={options.architecture} final_mesh_norm={final_norm} {initialization} "
              f"crossing_m2g_edges={crossing} test_windows=6", flush=True)
    if pool:
        pool.restore("before_check", rank)
    return model, loaders, args


def capture(case, checkpoint, directory, device, overrides):
    parallel = case != "reference"
    model, loaders, args = prepare(case, 2 if parallel else 1, device, overrides, checkpoint)
    rank = dist.get_rank()
    batch = next(iter(loaders["train"]))
    for dtype in TOLERANCE:
        def cast(batch):
            return [x.to(device, dtype) if x.is_floating_point() else x.to(device) for x in batch]

        model.to(device, dtype).train()
        # Keep the full-graph backward check within the memory of one 1080 Ti.
        offload = torch.autograd.graph.save_on_cpu() if device.type == "cuda" else nullcontext()
        with offload:
            loss, forecast, *grads = run(model, cast(batch), args.seed, parallel)
        output = {}
        if rank == 0:
            output["loss"] = loss.cpu()
            output["train_forecast"] = forecast.cpu()
            for (name, _), grad in zip(model.named_parameters(), grads, strict=True):
                output["grad/" + name] = grad.cpu()
        del grads, forecast, loss
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            for index, test_batch in enumerate(loaders["test"]):
                inputs = cast(test_batch)
                torch.manual_seed(args.seed + index)
                pred = model.unroll_prediction(inputs[0], *inputs[2:5])[0]
                if parallel:
                    pred = graph_parallel.gather_grid(model, pred)
                if rank == 0:
                    output[f"test/{index}"] = pred.cpu()
        if rank == 0:
            torch.save(output, directory / f"{case}-{dtype}.pt")


def compare(directory):
    failed = False
    for dtype, tolerance in TOLERANCE.items():
        results = {
            case: torch.load(directory / f"{case}-{dtype}.pt", map_location="cpu", weights_only=True)
            for case in CASES
        }
        for baseline, candidate in combinations(CASES, 2):
            expected, actual = results[baseline], results[candidate]
            if actual.keys() != expected.keys():
                raise ValueError(f"Inconsistent outputs for {candidate} and {baseline}")
            errors = {}
            for key, tensor in actual.items():
                ref = expected[key]
                if ref.shape != tensor.shape or ref.dtype != tensor.dtype:
                    raise ValueError(f"{candidate}/{key} differs in shape or precision")
                errors[key] = ((tensor - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
            ok = all(value <= tolerance for value in errors.values())
            worst = max((k for k in errors if k.startswith("grad/")), key=errors.get)
            test = max(errors[k] for k in errors if k.startswith("test/"))
            print(f"HALO_COMPARE {baseline} vs {candidate} {dtype} loss={errors['loss']:.3e} "
                  f"train_forecast={errors['train_forecast']:.3e} test_forecast={test:.3e} "
                  f"gradient={errors[worst]:.3e} ({worst}) tolerance={tolerance:g} "
                  f"-> {'OK' if ok else 'FAILED'}", flush=True)
            failed |= not ok
    if failed:
        raise SystemExit(1)
    print("HALO_CHECK PASSED", flush=True)


def init_device(name):
    if name == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    return device


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("case", choices=(*CASES, "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args, overrides = parser.parse_known_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.case == "compare":
        compare(args.directory)
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required")
    device = init_device(args.device)
    try:
        capture(args.case, args.checkpoint, args.directory, device, overrides)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
