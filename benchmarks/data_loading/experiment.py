"""Compare five H32 input pipelines, then train both models on the same GPU."""

import csv
import json
import math
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml

from neural_lam.experiment_config import input_path, launch_experiments, read_experiment
from neural_lam.study_windows import read_windows

PRESET = Path(__file__).with_name("h32.yaml")
CASES = {
    "A": ("scratch", 0),
    "B": ("tmpdir", 0),
    "C": ("scratch", 1),
    "D": ("tmpdir", 1),
    "E": ("tmpdir", 2),
}


def stage(config, destination):
    """Copy the manifest and its original relative layout once per job."""
    manifest = config.parents[2] / "windows.json"
    read_windows(manifest, config)
    size = json.loads(manifest.read_text())["bytes"]
    if shutil.disk_usage(destination).free < size + 1024**3:
        raise RuntimeError("Insufficient free space under TMPDIR for the 200-day copy")
    local = destination / "source_chunks" / "configs" / config.name
    start = perf_counter()
    shutil.copytree(config.parent, local.parent, ignore=shutil.ignore_patterns(".DS_Store", "._*"))
    shutil.copy2(manifest, destination / manifest.name)
    seconds = perf_counter() - start
    read_windows(destination / manifest.name, local)
    return local, seconds


def summarize(path, reference):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [r["target_date"] for r in rows]
    if len(rows) != 30 or len(set(dates)) != 30 or (reference and dates != reference):
        raise ValueError(f"{path}: inconsistent training windows or order")
    for i, row in enumerate(rows):
        if int(row["step"]) != i or row["warmup"] != str(i < 5):
            raise ValueError(f"{path}: invalid warm-up or step order")
        for key in ("wait_ms", "model_ms", "total_ms", "loss"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"{path}: non-finite {key}")
    timed = rows[5:]
    total = [float(row["total_ms"]) for row in timed]
    first_five = sum(float(row["total_ms"]) for row in rows[:5])
    # DataLoader creates new workers at each epoch. Count startup only once.
    return dates, dict(
        measured=len(timed),
        wait_ms=mean(float(row["wait_ms"]) for row in timed),
        model_ms=mean(float(row["model_ms"]) for row in timed),
        total_ms=mean(total), median_total_ms=median(total),
        first_five_s=first_five / 1000,
        estimated_train_epoch_s=(first_five + (132 - 5) * mean(total)) / 1000,
    )


def write_settings(settings, path, config, workers, selection):
    run = deepcopy(settings)
    run["data"].update(config_path=str(config), num_workers=workers)
    run["run"]["combinations"] = selection
    path.write_text(yaml.safe_dump(run))


def compare(settings, inputs, results):
    reference = None
    scores = []
    for label, (storage, workers) in CASES.items():
        folder = results / label
        folder.mkdir()
        preset = folder / "case.yaml"
        steps = folder / "steps.csv"
        write_settings(settings, preset, inputs[storage], workers, "single")
        print(f"LOADER_CASE case={label} storage={storage} workers={workers}", flush=True)
        try:
            launch_experiments(preset, "2", "benchmarks.data_loading.worker",
                               ["--steps-file", str(steps)])
        except subprocess.CalledProcessError as error:
            # A worker memory failure must never make that variant eligible.
            (folder / "failure.txt").write_text(str(error))
            print(f"LOADER_FAILED case={label} exit={error.returncode}", flush=True)
            continue
        reference, metrics = summarize(steps, reference)
        scores.append(dict(case=label, storage=storage, workers=workers, **metrics))
        print(f"LOADER_RESULT case={label} wait_ms={metrics['wait_ms']:.1f} "
              f"model_ms={metrics['model_ms']:.1f} total_ms={metrics['total_ms']:.1f} "
              f"estimated_train_epoch_s={metrics['estimated_train_epoch_s']:.1f}", flush=True)
    if not scores:
        raise RuntimeError("All five loader probes failed")
    scores.sort(key=lambda row: row["estimated_train_epoch_s"])
    with (results / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    return scores[0]


def main():
    if os.environ.get("SLURM_GPUS_ON_NODE") != "1":
        raise RuntimeError("Expected a single-GPU Slurm step")
    settings = read_experiment(PRESET)
    scratch = Path(input_path(settings["data"]["config_path"]))
    study = Path(input_path(settings["run"]["study_dir"]))
    job = "job-" + os.environ["SLURM_JOB_ID"]
    results = study.parent / "data-loading" / job
    results.mkdir(parents=True, exist_ok=False)
    print(f"LOADER_OUTPUT {results}", flush=True)
    with TemporaryDirectory(dir=os.environ["TMPDIR"], prefix="njord-200d-") as tmp:
        local, seconds = stage(scratch, Path(tmp))
        print(f"LOADER_COPY seconds={seconds:.2f} destination={local.parent}", flush=True)
        inputs = {"scratch": scratch, "tmpdir": local}
        winner = compare(settings, inputs, results)
        (results / "winner.json").write_text(json.dumps(
            dict(**winner, copy_seconds=seconds, source_config=str(scratch)), indent=2
        ))
        print(f"LOADER_WINNER case={winner['case']} storage={winner['storage']} "
              f"workers={winner['workers']}", flush=True)
        training = results / "training.yaml"
        write_settings(settings, training, inputs[winner["storage"]], winner["workers"], "all")
        print(f"FULL_TRAINING H32 | two fresh models | 20 epochs each | {study / job}", flush=True)
        launch_experiments(training, "2", "neural_lam.graph_parallel_run", [])


if __name__ == "__main__":
    main()
