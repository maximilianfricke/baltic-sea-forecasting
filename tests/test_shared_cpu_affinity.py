import os
import subprocess
from pathlib import Path

import pytest

from neural_lam.cpu_affinity import SharedCPUs, launch


def test_shared_pool_recovers_from_narrowed_mask(monkeypatch, capsys):
    allocated = {4, 5, 10, 11, 12, 13, 14, 15}
    current = set(allocated)

    def set_affinity(pid, ids):
        assert pid == 0
        current.clear()
        current.update(ids)

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(current), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", set_affinity, raising=False)
    pool = SharedCPUs.capture(8)
    current.intersection_update({4, 5})
    pool.restore("after_first_collective", rank=3)
    assert current == allocated
    assert "rank=3 phase=after_first_collective before=[4, 5]" in capsys.readouterr().out


def test_shared_pool_uses_allocation_or_reports_mismatch(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3}, raising=False)
    assert SharedCPUs.from_argument(None) is None
    assert SharedCPUs.capture(2).ids == {2, 3}
    with pytest.raises(RuntimeError, match="Expected 8 allocated CPUs"):
        SharedCPUs.capture(8)


def test_launcher_passes_slurm_step_ids_to_every_worker(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {5, 8}, raising=False)
    command = []
    monkeypatch.setattr(os, "execv", lambda executable, args: command.extend(args))
    launch(2, "tests.graph_parallel_check", ["--experiment", "my preset.yaml"])
    assert command[1:] == [
        "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=gpu",
        "-m", "tests.graph_parallel_check", "--experiment", "my preset.yaml",
        "--shared-cpus", "5,8",
    ]
    assert SharedCPUs.from_argument(command[-1]).ids == {5, 8}


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("explicit_yaml", [False, True])
@pytest.mark.parametrize("python_override", [None, "/custom env/bin/python"])
def test_batch_starts_one_slurm_task_with_all_cpus(
    tmp_path, monkeypatch, check, explicit_yaml, python_override
):
    batch = Path(__file__).resolve().parents[1] / "training_scripts/run_experiment.sbatch"
    fake_srun = tmp_path / "srun"
    fake_srun.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake_srun.chmod(0o755)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o755)
    monkeypatch.setenv("USER", "runner")
    if python_override is None:
        monkeypatch.delenv("PYTHON", raising=False)
    else:
        monkeypatch.setenv("PYTHON", python_override)
    args = ["my experiment.yaml"] if explicit_yaml else []
    if check:
        args.append("--check")
    extra_flags = ["--hidden_dim", "8"] if explicit_yaml else []
    child = subprocess.run(
        ["bash", "-c", 'module() { :; }; script=$1; shift; source "$script"', "test",
         str(batch), *args, *extra_flags],
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
                 SLURM_SUBMIT_DIR=str(tmp_path), SLURM_CPUS_PER_TASK="8",
                 SLURM_GPUS_ON_NODE="4"),
        capture_output=True, text=True, check=True,
    )
    expected_yaml = "my experiment.yaml" if explicit_yaml else "training_scripts/experiments/base.yaml"
    assert child.stdout.splitlines() == [
        "--exact", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
        "--gpus=4", "--cpu-bind=threads",
        python_override or "/scratch/users/runner/venvs/njord-pascal/bin/python",
        "neural_lam/experiment_config.py", expected_yaml, "8",
        "tests.graph_parallel_check" if check else "neural_lam.graph_parallel_run",
        *extra_flags,
    ]
