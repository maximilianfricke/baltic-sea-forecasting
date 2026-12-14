import csv
import json
import os
import subprocess
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xarray as xr

from neural_lam.experiment_config import launch_experiments
from neural_lam.graph_parallel_run import parse_args
from neural_lam.study_windows import read_windows, window_indices
from neural_lam.window_study import PhasePeaks, WindowStudy, forecast_mse


class DailyDataset:
    """Split-local time coordinate with the same length convention as WeatherDataset."""

    def __init__(self):
        dates = np.arange("2023-01-01", "2024-01-01", dtype="datetime64[D]")
        self.da_state = xr.DataArray(dates, coords={"time": dates}, dims="time")
        self.da_forcing = self.da_atmosphere_forcing = self.da_state
        self.da_boundary_forcing = None
        self.datastore = SimpleNamespace(is_forecast=False)
        self.split = "train"
        self.input_steps = self.num_past_forcing_steps = self.num_past_atmosphere_steps = 2
        self.num_past_boundary_steps = self.num_future_boundary_steps = 0
        self.num_future_forcing_steps = self.num_future_atmosphere_steps = 0
        self.ar_steps = 4

    def __len__(self):
        return len(self.da_state) - self.input_steps - self.ar_steps


@pytest.mark.parametrize("gpus,expected_cases", [(1, 2), (2, 4), (4, 4)])
def test_production_yaml_launches_unique_cases(monkeypatch, gpus, expected_cases):
    experiment = Path(__file__).resolve().parents[1] / "training_scripts/experiments/njord_200d.yaml"
    cases = []
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", str(gpus))
    monkeypatch.setattr(
        "neural_lam.experiment_config.subprocess.run",
        lambda command, check: cases.append((command[-3], command[-1])),
    )
    launch_experiments(experiment, str(2 * gpus), "neural_lam.graph_parallel_run", [])
    assert len(cases) == len(set(cases)) == expected_cases
    assert {architecture for architecture, _ in cases} == {"interaction_network", "graph_transformer"}


def test_every_legal_start_and_no_gaps():
    ds = DailyDataset()
    blocks = [(date(2023, m, 1), date(2023, m, 1) + timedelta(days=34)) for m in (1, 4, 7, 10)]
    starts = window_indices(ds, blocks)
    assert len(starts) == 120
    assert starts[:30] == list(range(30))
    assert starts[30] == 90
    assert starts[-1] == 302
    ds.ar_steps = 1
    assert len(window_indices(ds, blocks)) == 132
    ds.ar_steps = 4
    ds.num_future_atmosphere_steps = 1
    assert len(window_indices(ds, blocks)) == 116
    with pytest.raises(ValueError, match="too short"):
        window_indices(ds, [(date(2023, 1, 1), date(2023, 1, 6))])


def test_january_accuracy_launches_matched_single_gpu_cases(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    experiment = root / "training_scripts/experiments/njord_1deg_accuracy.yaml"
    monkeypatch.setenv("PWD", str(root))
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    cases = []

    def record(command, check):
        run, train = parse_args(command[4:])
        assert run.impl == "original" and run.paired_test
        assert not run.preload
        assert train[train.index("--ar_steps_train") + 1] == "1"
        assert train[train.index("--ar_steps_eval") + 1] == "1"
        assert train[train.index("--hidden_dim") + 1] == "64"
        ranges = read_windows(run.windows_file, "global_ocean_1.yaml")
        assert ranges["test"] == [(date(2023, 1, 23), date(2023, 1, 31))]
        cases.append((run.architecture, train))

    monkeypatch.setattr("neural_lam.experiment_config.subprocess.run", record)
    launch_experiments(experiment, "2", "neural_lam.graph_parallel_run", [])
    assert [name for name, _ in cases] == ["interaction_network", "graph_transformer"]
    assert cases[0][1] == cases[1][1]


def test_200d_accuracy_uses_january_model_on_analysis_windows(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    experiment = root / "training_scripts/experiments/njord_200d_accuracy.yaml"
    monkeypatch.setenv("USER", "student")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    cases = []

    def record(command, check):
        run, train = parse_args(command[4:])
        assert run.impl == "original" and run.paired_test and not run.preload
        assert run.window_limit is None and run.warmup_steps == 5
        assert run.study_dir == "/scratch/users/student/njord-results/accuracy-200d"
        assert run.windows_file == "../../windows.json"
        assert "--grad_checkpointing" in train
        expected = {
            "config_path": "/scratch/users/student/baltic-sea-forecasting-data/"
                           "njord-025-200d/source_chunks/configs/analysis_ocean.yaml",
            "graph": "global_cluster_analysis", "epochs": "20", "seed": "42",
            "ar_steps_train": "1", "ar_steps_eval": "1", "batch_size": "1",
            "hidden_dim": "64", "hidden_dim_grid": "32", "hidden_dim_mesh_nodes": "32",
            "hidden_dim_edge": "8", "processor_layers": "6", "encoder_processor_layers": "1",
            "prior_processor_layers": "1",
        }
        for key, value in expected.items():
            assert train[train.index("--" + key) + 1] == value
        cases.append((run.architecture, train))

    monkeypatch.setattr("neural_lam.experiment_config.subprocess.run", record)
    launch_experiments(experiment, "2", "neural_lam.graph_parallel_run", [])
    assert [name for name, _ in cases] == ["interaction_network", "graph_transformer"]
    assert cases[0][1] == cases[1][1]


@pytest.mark.parametrize("mode,failure,expected", [
    ("auto", "none", ["probe64", "full64"]),
    ("auto", "oom", ["probe64", "probe32", "full32"]),
    ("auto", "error", ["probe64"]),
    ("h64", "oom", ["probe64"]),
    ("h32", "none", ["probe32", "full32"]),
    ("h32", "oom", ["probe32"]),
])
def test_200d_probe_gates_full_job(tmp_path, mode, failure, expected):
    scripts = tmp_path / "training_scripts"
    scripts.mkdir()
    wrapper = Path(__file__).resolve().parents[1] / "training_scripts/accuracy_200d.sbatch"
    # Simulate only the inner Slurm step and redirect its scratch root.
    script = wrapper.read_text().replace("/scratch/users/$USER", str(tmp_path))
    (scripts / "run_experiment.sbatch").write_text("""\
set -eu
width=64
stage=full
epochs=preset
while (( $# )); do
    case "$1" in
        --study-dir) output=$2 ;;
        --window-limit) stage=probe ;;
        --epochs) epochs=$2 ;;
        --hidden_dim) width=$2 ;;
    esac
    shift
done
[[ $stage == probe && $epochs == 1 || $stage == full && $epochs == preset ]]
echo "$stage$width" >> calls
if [[ $stage == probe && $FAILURE != none && $width == "$FAIL_WIDTH" ]]; then
    if [[ $FAILURE == oom ]]; then
        mkdir -p "$output/job-123/model"
        echo '{}' > "$output/job-123/model/oom-rank-0.json"
    fi
    exit 1
fi
""")
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="123",
               SLURM_GPUS_ON_NODE="1", FAILURE=failure, FAIL_WIDTH="32" if mode == "h32" else "64")
    result = subprocess.run(["bash", "-c", script, "wrapper", mode], env=env)
    assert (tmp_path / "calls").read_text().splitlines() == expected
    assert (result.returncode == 0) == expected[-1].startswith("full")


def test_overlapping_validation_and_incomplete_copy(tmp_path):
    path = tmp_path / "windows.json"
    records = [dict(split=s, start="2023-01-01", end="2023-01-31") for s in ("train", "val")]
    path.write_text(json.dumps({"windows": records}))
    with pytest.raises(ValueError, match="Overlapping"):
        read_windows(path, tmp_path / "input.yaml")
    path.write_text(json.dumps({"windows": records, "bytes": 300, "file_count": 20}))
    with pytest.raises(ValueError, match="Incomplete dataset"):
        read_windows(path, tmp_path / "input.yaml")


def test_validation_weights_and_excludes_auxiliary_channel(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)
    # The two water cells have unequal area. The dry cell and the density
    # channel would dominate the result if either leaked into the metric.
    model = SimpleNamespace(eval=lambda: None, loss_mask=torch.tensor([[1., 1.], [3., 1.], [0., 1.]]))
    pred = torch.tensor([[[[1., 999.], [3., 999.], [float("nan"), 999.]],
                          [[2., 999.], [4., 999.], [float("nan"), 999.]]]])
    model.unroll_prediction = lambda *args: (pred, None)
    batch = [None, torch.zeros_like(pred), None, None, None, None]
    mse = forecast_mse(model, [batch, batch], lambda x: x, seed=42, nvar=1)
    torch.testing.assert_close(mse, torch.tensor([[7.], [13.]], dtype=torch.float64))


def test_paired_scores_use_last_input_and_actual_dates(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda x: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    weights = torch.tensor([[1.], [3.], [0.]])
    model = SimpleNamespace(eval=lambda: None, loss_mask=weights)
    # Two samples, two leads, one variable, and a masked dry cell.
    history = torch.full((2, 2, 3, 1), 100.)
    history[:, -1, :, 0] = torch.tensor([1., 3., float("nan")])
    target = torch.zeros_like(history)
    target[1] = 1.
    model.unroll_prediction = lambda *args: (torch.ones_like(target), None)
    dates = np.array([["2023-01-25", "2023-01-26"], ["2023-01-26", "2023-01-27"]])
    times = torch.from_numpy(dates.astype("datetime64[ns]").astype("int64"))
    days = []
    mse = forecast_mse(model, [(history, target, None, None, None, times)], lambda x: x, 42, 1, days)
    torch.testing.assert_close(mse, torch.full((2, 1), .5, dtype=torch.float64))
    study = WindowStudy.__new__(WindowStudy)
    study.directory, study.names, study.units = tmp_path, ["temperature"], ["K"]
    study.architecture, study.lead_hours = "graph_transformer", 24
    study.write_paired_test(days, torch.tensor([2.]))
    with (tmp_path / "test_by_date.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["target_date"] for row in rows] == list(dates.flat)
    assert [row["lead_hours"] for row in rows] == ["24", "48", "24", "48"]
    assert [float(row["model_rmse"]) for row in rows] == [2., 2., 0., 0.]
    assert [float(row["persistence_standardized_rmse"]) for row in rows] == pytest.approx(
        np.sqrt([7., 7., 3., 3.])
    )


def test_cuda_phase_peaks_preserve_run_peak_and_measure_each_phase(monkeypatch):
    allocated = [5]
    gib = 2**30
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: allocated[0] * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: (allocated[0] + 1) * gib)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    peaks = PhasePeaks(torch.device("cuda:2"))
    for forward, backward in [(2, 4), (3, 2)]:
        peaks.reset()
        allocated[0] = forward
        peaks.finish("forward")
        peaks.reset()
        allocated[0] = backward
        peaks.finish("backward")
    assert peaks.overall == 5 * gib
    assert peaks.record()["phases"] == {
        "forward": {"allocated_gib": 3, "reserved_gib": 4},
        "backward": {"allocated_gib": 4, "reserved_gib": 5},
    }


def test_test_metrics_use_best_validation_weights(tmp_path, monkeypatch):
    store = SimpleNamespace(
        get_vars_names=lambda _: ["temperature"],
        get_vars_units=lambda _: ["K"],
        step_length=24,
    )
    samples = torch.utils.data.Subset(SimpleNamespace(datastore=store), [0])
    loader = torch.utils.data.DataLoader(samples)
    loaders = {split: loader for split in ("train", "val", "test")}
    monkeypatch.setattr("neural_lam.window_study.study_loaders", lambda *a: loaders)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    manifest = tmp_path / "windows.json"
    manifest.write_text(json.dumps({"windows": []}))
    run = SimpleNamespace(
        window_limit=None, warmup_steps=0, windows_file=manifest,
        study_dir=tmp_path, architecture="graph_transformer", impl="original", paired_test=False,
    )
    args = SimpleNamespace(epochs=2, seed=42)
    study = WindowStudy(run, args, None, torch.device("cpu"), {})
    model = torch.nn.Linear(1, 1, bias=False)
    model.register_buffer("state_std", torch.tensor([3.0]))
    monkeypatch.setattr(
        "neural_lam.window_study.forecast_mse",
        lambda model, *a: model.weight.detach().square(),
    )
    with torch.no_grad():
        for epoch, value in [(1, 2.0), (2, 5.0)]:
            model.weight.fill_(value)
            study.validate(model, None, epoch, train_loss=1, train_seconds=1)
    study.test_best(model, None)
    with (study.directory / "test_rmse.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert int(row["best_epoch"]) == 1
    assert int(row["lead_hours"]) == 24
    assert float(row["standardized_rmse"]) == 2.0
    assert float(row["rmse"]) == 6.0
