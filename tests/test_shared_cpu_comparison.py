import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from dphpc.pnemo import bench, shared_cpus


def test_matched_launch_order():
    plan = bench.cases(4, "compare")
    groups = [(c["decoder_mesh_layer"], c["live_loader"]) for c in plan]
    assert len(plan) == 8
    assert len(set(groups[:4])) == 4
    assert groups[:4] == groups[4:][::-1]
    for case in plan:
        assert case["hidden_dim"] == 64 and case["checkpointing"] == "on"
        assert case["partitioner"] == "mtkahypar_km1"


def test_worker_and_parent_verify_actual_mask(tmp_path, monkeypatch):
    pool = [0, 1, 4, 5, 10, 11, 12, 13]
    monkeypatch.setenv("NJORD_SHARED_CPU_IDS", ",".join(map(str, pool)))
    masks = {101: pool[:4], 202: pool[:2]}
    monkeypatch.setattr(os, "getpid", lambda: 202)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: masks[pid or os.getpid()], raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: masks.update({pid or os.getpid(): cpus}), raising=False)
    with pytest.raises(RuntimeError, match="Expected eight"):
        shared_cpus.slurm_pool()
    shared_cpus.init_shared_worker(0, cpus=pool, directory=tmp_path, rank=3)
    monkeypatch.setattr(os, "getpid", lambda: 101)
    rank = shared_cpus.SharedRankCPUs(tmp_path, 3)
    rank.restore("before_loader")
    rank.check("after_first_batches", worker_alive=True)
    record = json.loads((tmp_path / "affinity-rank3.json").read_text())
    assert record["samples"]["after_first_batches"]["worker"] == {"pid": 202, "cpus": pool}
    assert shared_cpus.slurm_pool() == pool
    masks[202] = pool[:4]
    with pytest.raises(RuntimeError, match="PID 202"):
        rank.check("before_measurement", worker_alive=True)
    del masks[202]  # Cached workers have exited before the timed loop.
    rank.check("before_measurement", worker_alive=False)


def test_submit_compare_is_one_four_gpu_job(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "data"
    graph = source / "graphs/global_hierarchical_graph"
    graph.mkdir(parents=True)
    (graph / "mesh_features.pt").touch()
    (source / "global_ocean_1.yaml").touch()
    run = tmp_path / "runs"
    (run / "partitions/1deg").mkdir(parents=True)
    (tmp_path / "module").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "sbatch").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    for name in ("module", "sbatch"):
        (tmp_path / name).chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
               NJORD_DATA_ROOT=str(source), NJORD_RUN_DIR=str(run),
               NJORD_VENV=str(Path(sys.executable).parent.parent))
    result = subprocess.run(
        ["bash", "jobs/submit_transformer.sh", "4", "compare"],
        cwd=root, env=env, text=True, capture_output=True, check=True,
    )
    lines = result.stdout.splitlines()
    assert lines.count("--gpus=1080ti:4") == 1
    assert "--cpus-per-task=8" in lines and "--account=dphpc_4gpu" in lines
    assert lines[-3:] == ["dphpc/pnemo/bench.sbatch", "4", "compare"]
