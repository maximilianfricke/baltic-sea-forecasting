"""Experiment selection and main's shared time-window loader."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from neural_lam.experiment_config import launch_experiments, read_experiment
from neural_lam.graph_parallel_run import checkpoint_model_key, get_loader, get_owners, parse_args
from neural_lam.models.graph_layers import get_graph_layers


RUN_YAML = Path(__file__).resolve().parents[1] / "training_scripts/experiments/base.yaml"


def test_default_full_transformer_and_old_checkpoint_layout():
    arch = "graph_transformer_full"
    assert checkpoint_model_key(arch) == checkpoint_model_key("graph_transformer_full_norm") == arch
    x = torch.randn(2, 3, 8)
    for key in [arch, "graph_transformer_full_legacy"]:
        projection = get_graph_layers(key).mesh_output_projection(8, 4)
        saved = projection.state_dict(prefix="decoder.post_mesh_proj.")
        restored_key = checkpoint_model_key(arch, saved)
        assert restored_key == key
        restored = get_graph_layers(restored_key).mesh_output_projection(8, 4)
        restored.load_state_dict(projection.state_dict(), strict=True)
        torch.testing.assert_close(restored(x), projection(x))
    assert checkpoint_model_key("interaction_network", saved) == "graph_efm"
    assert checkpoint_model_key("graph_transformer", saved) == "graph_transformer"
    # An incomplete checkpoint must never silently disable the new norm.
    assert checkpoint_model_key(arch, {"decoder.post_mesh_proj.1.weight": x}) == arch


@pytest.mark.parametrize("selection", ["single", "all"])
@pytest.mark.parametrize("module", ["neural_lam.graph_parallel_run", "tests.graph_parallel_check"])
def test_launches_selected_cases_sequentially(tmp_path, monkeypatch, selection, module):
    path = tmp_path / "my experiment.yaml"
    settings = yaml.safe_load(RUN_YAML.read_text())
    settings["run"]["combinations"] = selection
    settings["run"]["epochs"] = 2
    settings["model"]["architecture"] = "graph_transformer"
    settings["parallel"].update(halo_backend="p2p", partition="lon_bands")
    path.write_text(yaml.safe_dump(settings))
    cases = []

    def run_case(command, *, check):
        assert check
        assert Path(command[1]).name == "cpu_affinity.py"
        assert command[2:4] == ["4", module]
        run, train = parse_args(command[4:])
        assert run.partition == "lon_bands"
        assert run.period == "3d"
        assert train[train.index("--epochs") + 1] == "2"
        cases.append((run.architecture, run.halo_backend))
        # An edit while the job runs must not affect subsequent cases.
        path.write_text("invalidated: true")

    monkeypatch.setattr(subprocess, "run", run_case)
    launch_experiments(path, "4", module, ["--period", "3d"])
    if selection == "single":
        assert cases == [("graph_transformer", "p2p")]
    else:
        assert cases == [
            ("interaction_network", "physicsnemo"), ("interaction_network", "p2p"),
            ("graph_transformer", "physicsnemo"), ("graph_transformer", "p2p"),
        ]


def test_failure_stops_the_remaining_cases(tmp_path, monkeypatch):
    path = tmp_path / "run.yaml"
    path.write_text("run: {combinations: all}")
    calls = []

    def fail_second(command, *, check):
        calls.append(command)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(17, command)

    monkeypatch.setattr(subprocess, "run", fail_second)
    with pytest.raises(subprocess.CalledProcessError) as error:
        launch_experiments(path, "4", "neural_lam.graph_parallel_run", [])
    assert error.value.returncode == 17
    assert len(calls) == 2


def test_invalid_selection_fails_before_launch(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("run: {combinations: everything}")
    with pytest.raises(ValueError, match="run.combinations"):
        launch_experiments(path, "4", "tests.graph_parallel_check", [])


@pytest.mark.parametrize("architecture", ["interaction_network", "graph_transformer"])
@pytest.mark.parametrize("backend", ["physicsnemo", "p2p"])
@pytest.mark.parametrize("method", ["rcb", "lon_bands"])
def test_one_yaml_selects_independent_run_options(tmp_path, architecture, backend, method):
    settings = yaml.safe_load(RUN_YAML.read_text())
    data_path = str(tmp_path / "ocean samples" / "january.yaml")
    settings["data"]["config_path"] = data_path
    settings["model"].update(
        architecture=architecture, hidden_dim=128, hidden_dim_grid=64,
        hidden_dim_mesh_nodes=96, hidden_dim_edge=32, processor_layers=5,
        encoder_processor_layers=2, prior_processor_layers=3,
    )
    settings["parallel"].update(halo_backend=backend, partition=method)
    settings["run"].update(ar_steps=2, seed=7, epochs=3, grad_checkpointing=False)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(settings))

    run, train = parse_args(["--experiment", str(path)])
    assert (run.architecture, run.halo_backend, run.partition) == (architecture, backend, method)
    assert "--no-grad_checkpointing" in train
    expected = {
        "--config_path": data_path, "--hidden_dim": "128", "--hidden_dim_grid": "64",
        "--hidden_dim_mesh_nodes": "96", "--hidden_dim_edge": "32", "--processor_layers": "5",
        "--encoder_processor_layers": "2", "--prior_processor_layers": "3",
        "--ar_steps_train": "2", "--ar_steps_eval": "2", "--seed": "7", "--epochs": "3",
    }
    for flag, value in expected.items():
        assert train[train.index(flag) + 1] == value


def test_base_is_relative_and_only_effective_paths_are_expanded(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_BASE_PATH", raising=False)
    (tmp_path / "base.yaml").write_text(
        'data: {config_path: "${MISSING_BASE_PATH}/unused.yaml"}\n'
        'run: {ar_steps: 4, grad_checkpointing: true}\n'
    )
    preset = tmp_path / "child.yaml"
    preset.write_text(
        "base: base.yaml\ndata: {config_path: local.yaml}\n"
        "run: {grad_checkpointing: false}\n"
    )
    _, args = parse_args(["--experiment", str(preset)])
    assert args == ["--config_path", "local.yaml", "--ar_steps_train", "4",
                    "--ar_steps_eval", "4", "--no-grad_checkpointing"]
    (tmp_path / "base.yaml").write_text("base: child.yaml\n")
    with pytest.raises(ValueError, match="Circular experiment base"):
        read_experiment(preset)


def test_yaml_expands_personal_input_and_cli_overrides(tmp_path, monkeypatch):
    path = tmp_path / "experiment.yaml"
    path.write_text(
        'data: {config_path: "${NJORD_DATA_ROOT}/global_ocean_1.yaml", '
        'loading: global_then_slice, preload: true}\n'
        'model: {architecture: graph_transformer, hidden_dim: 8}\n'
        'parallel: {halo_backend: p2p, partition: {method: lon_bands}}\n'
        'run: {ar_steps: 4, grad_checkpointing: true}\n'
    )
    monkeypatch.setenv("NJORD_DATA_ROOT", str(tmp_path))
    run, train = parse_args([
        "--experiment", str(path), "--halo-backend", "physicsnemo", "--no-preload"
    ])
    assert (run.architecture, run.halo_backend, run.partition, run.preload) == (
        "graph_transformer", "physicsnemo", "lon_bands", False
    )
    assert train == [
        "--config_path", str(tmp_path / "global_ocean_1.yaml"),
        "--hidden_dim", "8", "--ar_steps_train", "4", "--ar_steps_eval", "4",
        "--grad_checkpointing",
    ]
    monkeypatch.delenv("NJORD_DATA_ROOT")
    with pytest.raises(SystemExit):
        parse_args(["--experiment", str(path)])


def test_owner_file_selected_from_yaml(tmp_path):
    path = tmp_path / "owners.npz"
    np.savez(path, grid=[0, 1, 1], mesh_0=[1, 0], K=2)
    config = tmp_path / "experiment.yaml"
    config.write_text(f"parallel: {{partition: {{method: owners_file, path: {path}}}}}")
    run, _ = parse_args(["--experiment", str(config)])
    assert [a.tolist() for a in get_owners(run.partition, None, 2)] == [[0, 1, 1], [1, 0]]
    with pytest.raises(ValueError, match="GPU count"):
        get_owners(run.partition, None, 4)


def _viewer_graph():
    """Ring of 36 grid and 12 mesh nodes on the equator; every grid node
    between 0 and 90 degrees east receives 10 m2g edges, every other one 1."""
    from neural_lam.graph_viewer.graph import EdgeSet, Layer, ViewerGraph

    grid_lon = np.arange(-175, 180, 10.0)
    mesh_lon = np.arange(-165, 180, 30.0)
    near = np.abs((grid_lon[:, None] - mesh_lon[None] + 180) % 360 - 180).argmin(1)
    layers = [
        Layer("Grid", np.column_stack([grid_lon, 0 * grid_lon]), -1),
        Layer("Mesh 0", np.column_stack([mesh_lon, 0 * mesh_lon]), 0),
    ]
    grid = np.arange(len(grid_lon))
    g2m = np.stack([grid, near])
    receivers = np.repeat(grid, np.where((grid_lon > 0) & (grid_lon < 90), 10, 1))
    m2g = np.stack([near[receivers], receivers])
    mesh = np.arange(len(mesh_lon))
    m2m = np.stack([mesh, np.roll(mesh, 1)])
    edge_sets = [
        EdgeSet("g2m", "g2m", 0, 1, g2m),
        EdgeSet("m2g", "m2g", 1, 0, m2g),
        EdgeSet("m2m 0", "m2m", 1, 1, m2m),
    ]
    return ViewerGraph("tiny", False, layers, edge_sets)


def _cost_model(path):
    import json

    sets = ("g2m", "m2g", "m2m 0")
    path.write_text(json.dumps({
        "name": "tiny",
        "memory": {
            "node": {"Grid": 1.0, "Mesh 0": 1.0},
            "edge": {"g2m": 1.0, "m2g": 20.0, "m2m 0": 1.0},
        },
        "usage": {"edge": dict.fromkeys(sets, 1), "exchanges": dict.fromkeys(sets, 1)},
    }))
    return path


@pytest.mark.parametrize("method", ["lon_bands", "rcb"])
def test_cost_model_from_yaml_balances_modelled_load(tmp_path, monkeypatch, method):
    import neural_lam.graph_parallel_run as runner

    monkeypatch.setattr(runner, "load_viewer_graph", lambda *a: _viewer_graph())
    cost = _cost_model(tmp_path / "cost.json")
    config = tmp_path / "experiment.yaml"
    config.write_text(
        f"parallel: {{partition: {{method: {method}, cost_model: {cost}}}}}"
    )
    run, _ = parse_args(["--experiment", str(config)])
    assert (run.partition, run.partition_cost_model) == (method, str(cost))

    from neural_lam.graph_viewer.costs import CostModel, node_weights

    weights = node_weights(_viewer_graph(), CostModel.load(str(cost)))

    def imbalance(owners):
        load = sum(np.bincount(o, w, minlength=2) for o, w in zip(owners, weights))
        return load.max() / load.mean()

    args = SimpleNamespace(config_path="unused.yaml", graph="tiny")
    by_count = get_owners(run.partition, args, 2)
    by_load = get_owners(run.partition, args, 2, run.partition_cost_model)
    assert [len(o) for o in by_load] == [36, 12]
    # Balanced by grid nodes, the rank holding the heavy quadrant gets most
    # of the modelled load; balanced by the cost model, the load is shared.
    assert abs(np.diff(np.bincount(by_count[0], minlength=2))[0]) <= 2
    assert imbalance(by_count) > 1.3
    assert imbalance(by_load) < 1.1


def test_graph_strategies_receive_the_graph(monkeypatch):
    import neural_lam.graph_parallel_run as runner

    monkeypatch.setattr(runner, "load_viewer_graph", lambda *a: _viewer_graph())
    args = SimpleNamespace(config_path="unused.yaml", graph="tiny")
    owners = get_owners("chunks", args, 2)
    assert [o.tolist() for o in owners] == [[0] * 18 + [1] * 18, [0] * 6 + [1] * 6]
    owners = get_owners("per_layer_geo_rcb", args, 2)
    assert [np.bincount(o).tolist() for o in owners] == [[18, 18], [6, 6]]


def test_cost_model_rejected_where_it_has_no_effect(tmp_path):
    for method in ("chunks", "per_layer_geo_rcb", "mesh0_metis"):
        config = tmp_path / f"{method}.yaml"
        config.write_text(
            f"parallel: {{partition: {{method: {method}, cost_model: cost.json}}}}"
        )
        with pytest.raises(SystemExit):
            parse_args(["--experiment", str(config)])
    with pytest.raises(ValueError, match="does not use a cost model"):
        get_owners("chunks", None, 2, "cost.json")
    with pytest.raises(ValueError, match="not combined"):
        get_owners("owners.npz", None, 2, "cost.json")


def test_owner_file_with_world_size_checks_gpu_count(tmp_path):
    path = tmp_path / "owners.npz"
    np.savez(path, grid=[0, 1, 1], mesh_0=[1, 0], world_size=2)
    assert [a.tolist() for a in get_owners(str(path), None, 2)] == [[0, 1, 1], [1, 0]]
    with pytest.raises(ValueError, match="GPU count"):
        get_owners(str(path), None, 4)


def test_default_run_uses_main_model_and_finite_ordered_window():
    run, _ = parse_args([])
    assert (run.architecture, run.halo_backend, run.partition) == (
        "interaction_network", "physicsnemo", "rcb"
    )

    class Dataset(torch.utils.data.Dataset):
        datastore = SimpleNamespace(step_length=24)

        def __getitem__(self, index):
            return index

        def __len__(self):
            return 20

    data = SimpleNamespace(
        train_dataset=Dataset(), setup=lambda stage: None,
        multiprocessing_context=None,
    )
    loader = get_loader(data, SimpleNamespace(batch_size=2, num_workers=0), "1w")
    assert [b.tolist() for b in loader] == [[0, 1], [2, 3], [4, 5]]
    data.multiprocessing_context = "spawn"
    loader = get_loader(data, SimpleNamespace(batch_size=2, num_workers=2), "1w")
    assert loader.multiprocessing_context.get_start_method() == "spawn"


def test_inference_chunk_rows_from_yaml(tmp_path):
    config = tmp_path / "experiment.yaml"
    config.write_text("run: {mode: forecast, inference_chunk_rows: 65536}")
    run, train = parse_args(["--experiment", str(config)])
    assert (run.mode, run.inference_chunk_rows) == ("forecast", 65536)
    assert train == []
    assert parse_args([])[0].inference_chunk_rows is None


@pytest.mark.parametrize("method", ["model_bands", "model_refined"])
def test_model_strategies_lower_the_modelled_step_time(tmp_path, monkeypatch, method):
    import neural_lam.graph_parallel_run as runner
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.step_model import step_terms

    monkeypatch.setattr(runner, "load_viewer_graph", lambda *a: _viewer_graph())
    cost = _cost_model(tmp_path / "cost.json")
    config = tmp_path / "experiment.yaml"
    config.write_text(
        f"parallel: {{partition: {{method: {method}, cost_model: {cost}}}}}"
    )
    run, _ = parse_args(["--experiment", str(config)])
    args = SimpleNamespace(config_path="unused.yaml", graph="tiny")
    owners = get_owners(run.partition, args, 2, run.partition_cost_model)
    bands = get_owners("lon_bands", args, 2, run.partition_cost_model)
    model, graph = CostModel.load(str(cost)), _viewer_graph()
    assert [len(o) for o in owners] == [36, 12]
    assert all(set(o.tolist()) == {0, 1} for o in owners)
    modelled = step_terms(graph, owners, 2, model)
    assert modelled.time_ms <= step_terms(graph, bands, 2, model).time_ms
    assert modelled.span < 1.1 * modelled.span_ideal


def test_model_bands_needs_a_cost_model(tmp_path, monkeypatch):
    import neural_lam.graph_parallel_run as runner

    config = tmp_path / "experiment.yaml"
    config.write_text("parallel: {partition: model_bands}")
    with pytest.raises(SystemExit):
        parse_args(["--experiment", str(config)])
    monkeypatch.setattr(runner, "load_viewer_graph", lambda *a: _viewer_graph())
    args = SimpleNamespace(config_path="unused.yaml", graph="tiny")
    with pytest.raises(ValueError, match="needs a cost model"):
        get_owners("model_bands", args, 2)


def test_step_terms_by_hand():
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.step_model import step_terms

    graph = _viewer_graph()
    model = CostModel.uniform(graph)
    model.step_time = {"constant_ms": 1.0, "span_us": 1000.0, "traffic_us": 1000.0}
    owners = [np.zeros(36, dtype=np.int64), np.zeros(12, dtype=np.int64)]
    terms = step_terms(graph, owners, 2, model)
    # Everything on rank 0: span is all edges plus 0.75 per receiver node,
    # nothing crosses a border.
    edges = sum(es.n_edges for es in graph.edge_sets)
    nodes = 12 + 36 + 12  # receivers of g2m, m2g and m2m 0
    assert terms.span == pytest.approx(edges + 0.75 * nodes)
    assert terms.traffic == 0
    assert terms.time_ms == pytest.approx(1.0 + terms.span)


def test_refiner_bookkeeping_matches_recomputation():
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.step_model import _Refiner, step_terms

    graph = _viewer_graph()
    model = CostModel.uniform(graph)
    rng = np.random.default_rng(1)
    owners = [rng.integers(0, 3, len(layer)) for layer in graph.layers]
    refiner = _Refiner(graph, model, 3, owners, temperature=0.05)
    start = refiner.exact()
    best, best_owners = refiner.run(passes=3)
    constant = step_terms(graph, owners, 3, model).time_ms - start
    assert best <= start
    assert step_terms(graph, best_owners, 3, model).time_ms == pytest.approx(best + constant)
    assert step_terms(graph, refiner.owners, 3, model).time_ms == pytest.approx(
        refiner.exact() + constant
    )


def test_work_weights_scale_span():
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.step_model import step_terms

    graph = _viewer_graph()
    owners = [np.zeros(36, dtype=np.int64), np.zeros(12, dtype=np.int64)]
    uniform = CostModel.uniform(graph)
    weighted = CostModel.uniform(graph)
    weighted.edge_cost = {"m2g": 0.2}
    weighted.node_cost = {"m2g": 0.1}
    m2g = next(es for es in graph.edge_sets if es.name == "m2g")
    # Only the m2g term changes: 0.2 per edge and 0.1 per receiver instead of 1 and 0.75
    expected = step_terms(graph, owners, 2, uniform).span - (
        0.8 * m2g.n_edges + 0.65 * 36
    )
    assert step_terms(graph, owners, 2, weighted).span == pytest.approx(expected)
    assert weighted.work_weights("g2m") == (1.0, 0.75)


def test_default_yaml_uses_model_bands_with_a_matching_cost_model():
    from neural_lam.graph_viewer.costs import CostModel

    run, train = parse_args(["--experiment", str(RUN_YAML)])
    assert run.partition == "model_bands"
    model = CostModel.load(run.partition_cost_model)
    settings = yaml.safe_load(RUN_YAML.read_text())
    # The cost model is measured for the default model settings ...
    measured = model.source["train_model_args"].split()
    for key in (
        "hidden_dim", "hidden_dim_grid", "hidden_dim_mesh_nodes", "hidden_dim_edge",
        "processor_layers", "encoder_processor_layers", "prior_processor_layers",
    ):
        assert measured[measured.index(f"--{key}") + 1] == str(settings["model"][key])
    # ... and the default graph is built on first use from a recipe
    from neural_lam.known_graphs import RECIPES

    assert settings["data"]["graph"] in RECIPES
