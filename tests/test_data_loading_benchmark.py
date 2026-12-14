"""Local, single-process checks for the separate 200-day loader experiment."""

import csv
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest
import torch
import yaml

from benchmarks.data_loading import experiment, worker
from neural_lam.experiment_config import read_experiment
from neural_lam.graph_parallel_run import parse_args


def make_data(root):
    config = root / "source_chunks/configs/analysis_ocean.yaml"
    config.parent.mkdir(parents=True)
    config.write_bytes(b"ocean")
    windows = [dict(split=name, start=f"2023-0{i}-01", end=f"2023-0{i}-20")
               for i, name in enumerate(("train", "val", "test"), 1)]
    (root / "windows.json").write_text(json.dumps(
        dict(bytes=5, file_count=1, windows=windows)
    ))
    return config


def make_steps(path, total=100, startup=0):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "warmup", "target_date", "wait_ms", "model_ms", "total_ms", "loss"))
        for i in range(30):
            ms = total + (startup if i == 0 else 0)
            writer.writerow((i, i < 5, date(2023, 1, 1) + timedelta(days=i), ms - 10, 10, ms, 1))


@pytest.mark.parametrize("failure,winning", [(False, "D"), (True, "C")])
def test_benchmark_and_fresh_training(monkeypatch, tmp_path, failure, winning):
    source = make_data(tmp_path / "data")
    output = tmp_path / "results"
    preset = read_experiment(experiment.PRESET)
    preset["data"]["config_path"] = str(source)
    preset["run"]["study_dir"] = str(output / "accuracy-200d")
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(preset))
    monkeypatch.setattr(experiment, "PRESET", path)
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    calls, training = [], []

    def launch(command, check):
        assert command[2] == "2" and check
        run, train = parse_args(command[4:])
        def flags(name):
            return train[train.index("--" + name) + 1]

        config = Path(flags("config_path"))
        assert config.read_bytes() == b"ocean"
        assert [flags("hidden_dim" + k) for k in ("", "_grid", "_mesh_nodes", "_edge")] == [
            "32", "16", "16", "4"
        ]
        assert flags("ar_steps_train") == flags("ar_steps_eval") == "1"
        assert run.impl == "original" and run.paired_test and not run.preload
        assert flags("seed") == "42" and flags("epochs") == "20"
        selection = ("scratch" if config == source else "tmpdir", int(flags("num_workers")))
        if command[3] == "benchmarks.data_loading.worker":
            assert run.architecture == "interaction_network"
            steps = Path(command[command.index("--steps-file") + 1])
            label = steps.parent.name
            calls.append((label, selection))
            if failure and label == "D":
                raise subprocess.CalledProcessError(1, command)
            # E has the lowest steady-state time but an expensive startup.
            make_steps(steps, dict(A=100, B=90, C=80, D=70, E=60)[label],
                       5000 if label == "E" else 0)
        else:
            assert command[3] == "neural_lam.graph_parallel_run"
            assert run.window_limit is None and "--load" not in train
            assert selection == experiment.CASES[winning]
            training.append(run.architecture)

    monkeypatch.setattr(subprocess, "run", launch)
    experiment.main()
    assert calls == [
        ("A", ("scratch", 0)), ("B", ("tmpdir", 0)), ("C", ("scratch", 1)),
        ("D", ("tmpdir", 1)), ("E", ("tmpdir", 2)),
    ]
    assert training == ["interaction_network", "graph_transformer"]
    results = output / "data-loading/job-456"
    assert json.loads((results / "winner.json").read_text())["case"] == winning
    assert (results / "summary.csv").is_file() and source.exists()
    assert not list(tmp_path.glob("njord-200d-*"))
    with pytest.raises(FileExistsError):
        experiment.main()


def test_measure_uses_first_30_shuffled_training_dates(monkeypatch):
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    days = torch.arange(132) * 86400_000_000_000
    data = torch.utils.data.TensorDataset(*([days] * 6))

    def loader():
        return torch.utils.data.DataLoader(
            data, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(42)
        )

    model = torch.nn.Linear(1, 1)
    model.configure_optimizers = lambda: {"optimizer": torch.optim.SGD(model.parameters(), lr=0.001)}
    model.training_step = lambda batch: model.weight.square().sum()
    rows = worker.measure(model, loader(), torch.device("cpu"), 42, 30, 5)
    expected = [date(1970, 1, 1) + timedelta(days=int(x[5].item()) // 86400_000_000_000)
                for x in loader()]
    assert [r["target_date"] for r in rows] == [d.isoformat() for d in expected[:30]]
    assert sum(r["warmup"] for r in rows) == 5
    assert all(r["total_ms"] >= max(r["wait_ms"], r["model_ms"]) for r in rows)


def test_rejects_mismatched_dates_and_damaged_stores(tmp_path):
    steps = tmp_path / "steps.csv"
    make_steps(steps)
    dates, score = experiment.summarize(steps, None)
    assert score["measured"] == 25 and score["estimated_train_epoch_s"] == pytest.approx(13.2)
    with pytest.raises(ValueError, match="inconsistent"):
        experiment.summarize(steps, dates[::-1])
    source = make_data(tmp_path / "input")
    source.write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete"):
        experiment.stage(source, tmp_path)
