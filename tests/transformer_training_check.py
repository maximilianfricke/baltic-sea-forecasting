"""Two matched January epochs on one device and with two distributed halo backends."""

import argparse
import hashlib
import json
import math
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector

from neural_lam import graph_parallel
from tests.graph_parallel_check import TOLERANCE
from tests.transformer_halo_check import init_device, prepare

CASES = ("reference-1", "physicsnemo-2", "p2p-2", "physicsnemo-4", "p2p-4")
EPOCHS, TRAIN_WINDOWS, TEST_WINDOWS = 2, 11, 6


def train(case, directory, device, overrides):
    backend, size = case.split("-")
    parallel = backend != "reference"
    model, loaders, args = prepare(backend, int(size), device, [*overrides, "--epochs", str(EPOCHS)])
    model.to(device, torch.float32).train()
    if len(loaders["train"]) != TRAIN_WINDOWS or args.batch_size != 1:
        raise ValueError("Expected eleven single-window training batches")
    # Check the actual binary parameter values on every rank, before creating AdamW.
    weights = parameters_to_vector(model.parameters()).detach().cpu().numpy()
    digest = hashlib.sha256(weights.tobytes()).hexdigest()
    fingerprint = directory / "initial.sha256"
    if not parallel:
        fingerprint.write_text(digest)
    if digest != fingerprint.read_text():
        raise ValueError(f"{case} rank {dist.get_rank()} started with different weights")
    primary = dist.get_rank() == 0
    if primary:
        print(f"TRAIN_START case={case} initial_sha256={digest} seed={args.seed}", flush=True)
    optim = model.configure_optimizers()
    optimizer, scheduler = optim["optimizer"], optim["lr_scheduler"]["scheduler"]
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    losses, gradients, predictions = [], [], []
    dates = {"train": [], "test": []}
    for epoch in range(EPOCHS):
        for step, batch in enumerate(loaders["train"]):
            dates["train"].append(batch[5].item())
            inputs = [x.to(device) for x in batch]
            torch.manual_seed(args.seed + epoch * TRAIN_WINDOWS + step)
            optimizer.zero_grad(set_to_none=True)
            # The 1-GPU reference has to backpropagate through the complete graph.
            offload = torch.autograd.graph.save_on_cpu() if device.type == "cuda" else nullcontext()
            with offload:
                loss = model.training_step(inputs)
                loss.backward()
            if parallel:
                graph_parallel.all_reduce_gradients(model)
            if primary:
                losses.append(loss.item())
                grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params.values()]
                gradients.append(parameters_to_vector(grads).detach().cpu())
            optimizer.step()
        scheduler.step()
        if primary:
            print(f"TRAIN_EPOCH case={case} epoch={epoch+1} updates={len(losses)} "
                  f"last_loss={losses[-1]:.8g}", flush=True)

    model.eval()
    with torch.no_grad():
        for index, batch in enumerate(loaders["test"]):
            dates["test"].append(batch[5].item())
            inputs = [x.to(device) for x in batch]
            torch.manual_seed(args.seed + index)
            forecast = model.unroll_prediction(inputs[0], *inputs[2:5])[0]
            if parallel:
                forecast = graph_parallel.gather_grid(model, forecast)
            if primary:
                predictions.append(forecast.cpu())
    # Verify the complete ordered batch sequence, including on non-primary ranks.
    date_file = directory / "dates.json"
    if not parallel:
        date_file.write_text(json.dumps(dates))
    if dates != json.loads(date_file.read_text()):
        raise ValueError(f"{case} rank {dist.get_rank()} saw different windows")
    if primary:
        torch.save({
            "loss": torch.tensor(losses, dtype=torch.float64),
            "gradients": torch.stack(gradients),
            "parameters": {name: p.numel() for name, p in params.items()},
            "forecast": torch.stack(predictions),
        }, directory / f"{case}.pt")


def compare_pair(baseline, candidate):
    loss, grad, forecast = (baseline[k] for k in ("loss", "gradients", "forecast"))
    params = baseline["parameters"]
    for key in ("loss", "gradients", "forecast"):
        if baseline[key].shape != candidate[key].shape or baseline[key].dtype != candidate[key].dtype:
            raise ValueError(f"Different {key} shape or dtype")
    if (list(params.items()) != list(candidate["parameters"].items())
            or grad.shape != (EPOCHS * TRAIN_WINDOWS, sum(params.values()))
            or loss.shape != (EPOCHS * TRAIN_WINDOWS,) or len(forecast) != TEST_WINDOWS):
        raise ValueError("Incomplete or mismatched run")
    def relative(diff, scale):
        return diff / scale.clamp_min(1e-30)

    # First update: the project criterion for each individual parameter tensor.
    first = (candidate["gradients"][0] - grad[0]).abs()
    first_errors = {
        name: relative(d.max(), g.abs().max()).item()
        for name, d, g in zip(params, first.split(list(params.values())),
                              grad[0].split(list(params.values())), strict=True)
    }
    worst = max(first_errors, key=first_errors.get)
    # Subsequent updates can follow slightly different optimizer trajectories.
    # Compare the full gradient vector at every step and each held-out forecast.
    grad_errors = [
        relative(torch.linalg.vector_norm(a.double() - b), torch.linalg.vector_norm(b.double())).item()
        for a, b in zip(candidate["gradients"], grad, strict=True)
    ]
    forecast_errors = [
        relative((a - b).abs().max(), b.abs().max()).item()
        for a, b in zip(candidate["forecast"], forecast, strict=True)
    ]
    loss_errors = relative((candidate["loss"] - loss).abs(), loss.abs()).tolist()
    tol = TOLERANCE[torch.float32]
    return {
        "first_gradient_max_relative": first_errors[worst], "first_gradient_parameter": worst,
        "relative_loss_per_update": loss_errors, "relative_l2_gradient_per_update": grad_errors,
        "relative_forecast_per_window": forecast_errors,
        "first_update_ok": all(x <= tol for x in (*first_errors.values(), loss_errors[0])),
        "trajectory_ok": all(x <= tol for x in (*loss_errors, *grad_errors, *forecast_errors)),
    }


def compare(directory, report):
    runs = {case: torch.load(directory / f"{case}.pt", map_location="cpu", weights_only=True)
            for case in CASES}
    pairs = {}
    for a, b in combinations(CASES, 2):
        stats = compare_pair(runs[a], runs[b])
        pairs[f"{a} vs {b}"] = stats
        print(f"TRAIN_COMPARE {a} vs {b} first_gradient={stats['first_gradient_max_relative']:.3e} "
              f"max_loss={max(stats['relative_loss_per_update']):.3e} "
              f"max_gradient_l2={max(stats['relative_l2_gradient_per_update']):.3e} "
              f"max_forecast={max(stats['relative_forecast_per_window']):.3e} "
              f"first_update={'OK' if stats['first_update_ok'] else 'FAILED'} "
              f"trajectory={'OK' if stats['trajectory_ok'] else 'FAILED'}", flush=True)
    # JSON null records a non-finite measurement; the case still fails.
    def finite(value):
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite(v) for v in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value

    passed = all(p["first_update_ok"] and p["trajectory_ok"] for p in pairs.values())
    report.write_text(json.dumps(finite({
        "passed": passed, "tolerance": TOLERANCE[torch.float32], "dtype": "float32",
        "initial_sha256": (directory / "initial.sha256").read_text(),
        "dates": json.loads((directory / "dates.json").read_text()),
        "training_loss": {k: v["loss"].tolist() for k, v in runs.items()}, "comparisons": pairs,
    }), indent=2, allow_nan=False) + "\n")
    print(f"TRAINING_CHECK {'PASSED' if passed else 'FAILED'} report={report}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("case", choices=(*CASES, "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--report", type=Path)
    args, overrides = parser.parse_known_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.case == "compare":
        if not args.report:
            parser.error("--report is required for compare")
        raise SystemExit(0 if compare(args.directory, args.report) else 1)
    device = init_device(args.device)
    try:
        train(args.case, args.directory, device, overrides)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
