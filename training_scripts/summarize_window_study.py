"""Print a tab-separated comparison from one job's case directories."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


def comparison(directory):
    cases = sorted(path for path in directory.iterdir() if path.is_dir())
    if not cases:
        raise ValueError(f"No case directories in {directory}")
    for case in cases:
        if list(case.glob("oom-rank-*.json")):
            yield (case.name, "cuda_oom")
            continue
        if not (case / "test_rmse.csv").is_file():
            yield (case.name, "incomplete")
            continue
        bench = json.loads((case / "benchmark.json").read_text())
        with (case / "test_rmse.csv").open() as stream:
            errors = list(csv.DictReader(stream))
        with (case / "epochs.csv").open() as stream:
            epochs = list(csv.DictReader(stream))
        best = next(row for row in epochs if row["epoch"] == errors[0]["best_epoch"])
        mse_sum = sum(float(row["standardized_rmse"]) ** 2 for row in errors)
        rmse = math.sqrt(mse_sum / len(errors))
        phases = [r["phases"] for r in bench["training_phase_peaks"]]
        peaks = [
            max((p[key]["allocated_gib"] for p in phases if key in p), default=None)
            for key in ("forward", "backward")
        ]
        yield (case.name, "complete", bench["measured_steps"], bench["mean_ms"],
               bench["median_ms"], *peaks, best["epoch"], best["val_loss_standardized_mse"], rmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_directory", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    columns = ("case", "status", "measured_steps", "mean_ms", "median_ms",
               "forward_max_GiB", "backward_max_GiB", "best_epoch",
               "val_standardized_mse", "test_standardized_rmse")
    writer.writerow(columns)
    for row in comparison(args.job_directory):
        writer.writerow(row + ("",) * (len(columns) - len(row)))
