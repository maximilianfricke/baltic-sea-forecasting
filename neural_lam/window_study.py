"""Held-out forecast evaluation and benchmark outputs for the windowed study."""

import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist

from .study_windows import study_loaders


class PhasePeaks:
    """Measure absolute PyTorch CUDA peaks after warm-up, one record per rank."""

    def __init__(self, device):
        self.device = device
        self.overall = 0
        self.phases = {}

    def reset(self):
        if self.device.type == "cuda":
            self.overall = max(self.overall, torch.cuda.max_memory_allocated(self.device))
            torch.cuda.reset_peak_memory_stats(self.device)

    def finish(self, phase):
        if self.device.type == "cuda":
            allocated = torch.cuda.max_memory_allocated(self.device)
            reserved = torch.cuda.max_memory_reserved(self.device)
            self.overall = max(self.overall, allocated)
            previous = self.phases.get(phase, (0, 0))
            self.phases[phase] = (max(previous[0], allocated), max(previous[1], reserved))

    def record(self):
        return {
            "rank": dist.get_rank(),
            "device": str(self.device),
            "phases": {
                key: {"allocated_gib": values[0] / 2**30, "reserved_gib": values[1] / 2**30}
                for key, values in self.phases.items()
            },
        }


def spatial_squared_error(prediction, target, weights):
    error = prediction - target
    # Exclude dry cells even if their padded values are NaN.
    error.masked_fill_(weights == 0, 0)
    return (error.square_() * weights).sum(dim=2, dtype=torch.float64)


@torch.no_grad()
def forecast_mse(model, loader, to_device, seed, nvar, paired_days=None):
    """Global weighted SSE / weight per lead and physical variable in standardized space."""
    model.eval()
    weights = model.loss_mask[:, :nvar]
    weight_per_var = weights.sum(dim=0, dtype=torch.float64)
    if paired_days is not None:
        global_weight = weight_per_var.clone()
        dist.all_reduce(global_weight)
    samples = 0
    squared = None
    for step, batch in enumerate(loader):
        batch = to_device(batch)
        torch.manual_seed(seed + step)
        forecast, _ = model.unroll_prediction(batch[0], *batch[2:5])
        target = batch[1][..., :nvar]
        forecast_sse = spatial_squared_error(forecast[..., :nvar], target, weights)
        part = forecast_sse.sum(dim=0)
        if paired_days is not None:
            persistence = batch[0][:, -1:, :, :nvar]
            persistence_sse = spatial_squared_error(persistence, target, weights)
            daily = torch.stack((forecast_sse, persistence_sse))
            dist.all_reduce(daily)
            daily /= global_weight
            if not torch.isfinite(daily).all():
                raise ValueError("Non-finite model or persistence error in the paired test")
            if dist.get_rank() == 0:
                paired_days.append((batch[5].cpu(), daily.cpu()))
        if squared is None:
            squared = torch.zeros_like(part)
        squared += part
        samples += forecast.size(0)
    denominator = weight_per_var * samples
    dist.all_reduce(squared)
    dist.all_reduce(denominator)
    mse = squared / denominator
    if not torch.isfinite(mse).all():
        raise ValueError("Non-finite forecast metric: check the input chunks, mask and model")
    return mse.cpu()


def case_directory(run):
    directory = Path(run.study_dir)
    if "SLURM_JOB_ID" in os.environ:
        directory /= "job-" + os.environ["SLURM_JOB_ID"]
    backend = run.halo_backend if run.impl == "parallel" else "none"
    return directory / f"{run.architecture}-{backend}-{dist.get_world_size()}r"


class WindowStudy:
    def __init__(self, run, args, data, device, blocks):
        self.loaders = study_loaders(data, args, blocks, run.window_limit)
        if args.epochs < 1 or not 0 <= run.warmup_steps < args.epochs * len(self.loaders["train"]):
            raise ValueError("Need at least one training step after benchmark warm-up")
        self.peaks = PhasePeaks(device)
        store = self.loaders["train"].dataset.dataset.datastore
        self.names = store.get_vars_names("state")
        self.units = store.get_vars_units("state")
        self.lead_hours = store.step_length
        self.seed = args.seed
        self.paired_test = run.paired_test
        self.architecture = run.architecture
        self.directory = case_directory(run)
        self.best_loss = math.inf
        self.best_epoch = None
        if dist.get_rank() == 0:
            self.directory.mkdir(parents=True, exist_ok=False)
            metadata = {
                "runner": vars(run), "training_args": vars(args),
                "ranks": dist.get_world_size(), "device": str(device),
                "samples": {split: len(loader.dataset) for split, loader in self.loaders.items()},
                "windows": json.loads(Path(run.windows_file).read_text())["windows"],
            }
            (self.directory / "config.json").write_text(json.dumps(metadata, indent=2, default=str))
            print(f"Study output: {self.directory} | samples={metadata['samples']}", flush=True)
        dist.barrier()

    def validate(self, model, to_device, epoch, train_loss, train_seconds):
        mse = forecast_mse(model, self.loaders["val"], to_device, self.seed, len(self.names))
        loss = mse.mean().item()
        better = loss < self.best_loss
        if better:
            self.best_loss, self.best_epoch = loss, epoch
        if dist.get_rank() == 0:
            if better:
                temp = self.directory / "best.pt.tmp"
                torch.save({"epoch": epoch, "val_loss": loss, "state_dict": model.state_dict()}, temp)
                temp.replace(self.directory / "best.pt")
            with (self.directory / "epochs.csv").open("a", newline="") as stream:
                writer = csv.writer(stream)
                if epoch == 1:
                    writer.writerow(("epoch", "train_loss", "val_loss_standardized_mse", "training_seconds"))
                writer.writerow((epoch, train_loss, loss, train_seconds))
            print(f"Epoch {epoch}: validation MSE={loss:.6g}, best epoch={self.best_epoch}", flush=True)
        model.train()

    def test_best(self, model, to_device):
        # All ranks share the scratch directory and the learned parameters.
        dist.barrier()
        checkpoint = torch.load(self.directory / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        paired_days = [] if self.paired_test else None
        mse = forecast_mse(model, self.loaders["test"], to_device, self.seed, len(self.names), paired_days)
        if dist.get_rank() == 0:
            std = model.state_std[:len(self.names)].detach().cpu()
            temp = self.directory / "test_rmse.csv.tmp"
            with temp.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("best_epoch", "lead_hours", "variable", "unit", "rmse", "standardized_rmse"))
                for lead, errors in enumerate(mse.sqrt(), start=1):
                    for var, value in enumerate(errors):
                        writer.writerow((checkpoint["epoch"], lead * self.lead_hours, self.names[var],
                                         self.units[var], (value * std[var]).item(), value.item()))
            if paired_days is not None:
                self.write_paired_test(paired_days, std)
            temp.replace(self.directory / "test_rmse.csv")
            print(f"Tested best epoch {checkpoint['epoch']}: {self.directory / 'test_rmse.csv'}", flush=True)

    def write_paired_test(self, days, std):
        """Save matched model and persistence errors in native and standardized units."""
        temp = self.directory / "test_by_date.csv.tmp"
        with temp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("target_date", "lead_hours", "variable", "unit", "model_rmse",
                             "persistence_rmse", "model_standardized_rmse", "persistence_standardized_rmse"))
            for times, daily_mse in days:
                rmse = daily_mse.sqrt()
                for sample, targets in enumerate(times.tolist()):
                    for lead, nanos in enumerate(targets):
                        date = datetime.fromtimestamp(nanos // 10**9, tz=timezone.utc).date().isoformat()
                        for var, name in enumerate(self.names):
                            model, persistence = rmse[:, sample, lead, var].tolist()
                            writer.writerow((date, (lead + 1) * self.lead_hours, name, self.units[var],
                                             model * std[var].item(), persistence * std[var].item(),
                                             model, persistence))
        temp.replace(self.directory / "test_by_date.csv")
        # Pool squared errors across the same dates and physical variables before taking the root.
        scores = torch.cat([daily for _, daily in days], dim=1).mean(dim=(1, 3)).sqrt()
        for lead, (model, persistence) in enumerate(scores.T.tolist(), start=1):
            print(f"ACCURACY architecture={self.architecture} lead_hours={lead * self.lead_hours} "
                  f"test_windows={sum(len(times) for times, _ in days)} standardized_rmse={model:.6f} "
                  f"persistence_standardized_rmse={persistence:.6f}", flush=True)
