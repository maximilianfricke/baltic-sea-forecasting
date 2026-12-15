"""Read a graph experiment YAML and launch its selected cases in a Slurm step."""

import math
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ARCHITECTURES = {
    "interaction_network": "graph_efm",
    "graph_transformer": "graph_transformer",
    "graph_transformer_full": "graph_transformer_full",
    "graph_transformer_full_norm": "graph_transformer_full",  # earlier YAML alias
}
HALO_BACKENDS = ("physicsnemo", "p2p")


def comparison_models(settings):
    """Preserve the original pair unless the full transformer was requested."""
    architecture = settings.get("model", {}).get("architecture")
    if architecture in ("graph_transformer_full", "graph_transformer_full_norm"):
        return (architecture, "interaction_network")
    return ("interaction_network", "graph_transformer")


# Each setting uses the same parser as a command-line invocation. Keys mapped
# to two options configure the training and forecasting horizons together.
OPTIONS = {
    "data": {
        "config_path": "--config_path",
        "windows_file": "--windows-file",
        "graph": "--graph",
        "num_workers": "--num_workers",
    },
    "model": {
        "architecture": "--architecture",
        "hidden_dim": "--hidden_dim",
        "hidden_dim_grid": "--hidden_dim_grid",
        "hidden_dim_mesh_nodes": "--hidden_dim_mesh_nodes",
        "hidden_dim_edge": "--hidden_dim_edge",
        "processor_layers": "--processor_layers",
        "encoder_processor_layers": "--encoder_processor_layers",
        "prior_processor_layers": "--prior_processor_layers",
    },
    "parallel": {"halo_backend": "--halo-backend"},
    "run": {
        "mode": "--mode",
        "impl": "--impl",
        "period": "--period",
        "batch_size": "--batch_size",
        "ar_steps": "--ar_steps_train --ar_steps_eval",
        "epochs": "--epochs",
        "optimizer": "--optimizer",
        "seed": "--seed",
        "inference_chunk_rows": "--inference-chunk-rows",
        "metrics_json": "--metrics-json",
        "study_dir": "--study-dir",
        "warmup_steps": "--warmup-steps",
    },
}


def mapping(value, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a YAML mapping")
    return value


def input_path(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty path")
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {value}")
    return str(Path(expanded).expanduser())


def partition_arguments(value):
    """Runner options for ``parallel.partition``."""
    # Only workers import the graph library. The Slurm launcher stays lightweight.
    from .graph_viewer.partition import (
        STRATEGIES,
        accepts_cost_model,
        needs_cost_model,
    )

    spec = {"method": value} if isinstance(value, str) else mapping(value, "parallel.partition")
    method = spec.get("method")
    if isinstance(method, str) and method in STRATEGIES:
        if set(spec) == {"method"}:
            if needs_cost_model(method):
                raise ValueError(f"parallel.partition {method} needs a cost_model")
            return ["--partition", method]
        if set(spec) == {"method", "cost_model"}:
            if not accepts_cost_model(method):
                raise ValueError(
                    f"parallel.partition {method} does not use a cost_model"
                )
            return [
                "--partition", method,
                "--partition-cost-model", input_path(spec["cost_model"]),
            ]
    if set(spec) == {"method", "path"} and method == "owners_file":
        path = input_path(spec["path"])
        if path.endswith(".npz"):
            return ["--partition", path]
        raise ValueError("owners_file requires a .npz file")
    raise ValueError(
        f"Invalid parallel.partition {value!r}. Available strategies: {', '.join(STRATEGIES)}"
    )


def read_experiment(path, parents=()):
    """Resolve base files relative to the YAML that names them."""
    path = Path(path).resolve()
    if path in parents:
        chain = " -> ".join(str(p) for p in (*parents, path))
        raise ValueError(f"Circular experiment base: {chain}")
    try:
        config = mapping(yaml.safe_load(path.read_text()), "experiment")
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid experiment YAML in {path}: {error}") from error
    settings = {}
    if "base" in config:
        base = input_path(config.pop("base"))
        settings = read_experiment(path.parent / base, (*parents, path))
    for section, values in config.items():
        settings.setdefault(section, {}).update(mapping(values, section))
    return settings


def take_run_selection(settings):
    selection = settings.get("run", {}).pop("combinations", "single")
    if selection not in ("single", "all"):
        raise ValueError(f"run.combinations must be 'single' or 'all', got {selection!r}")
    return selection


def experiment_arguments(path):
    settings = read_experiment(path)
    if take_run_selection(settings) == "all":
        raise ValueError("Use run_experiment.sbatch to launch run.combinations: all")
    args = []
    for section, options in settings.items():
        if section not in OPTIONS:
            raise ValueError(f"Unknown experiment section {section}")
        for key, value in options.items():
            name = f"{section}.{key}"
            if name == "data.loading":
                if value != "global_then_slice":
                    raise ValueError("Expected data.loading: global_then_slice")
            elif name in ("data.preload", "run.grad_checkpointing", "run.paired_test"):
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be true or false")
                if name == "data.preload":
                    args.append("--preload" if value else "--no-preload")
                elif name == "run.paired_test":
                    if value:
                        args.append("--paired-test")
                else:
                    args.append("--grad_checkpointing" if value else "--no-grad_checkpointing")
            elif name == "parallel.partition":
                args.extend(partition_arguments(value))
            elif name in ("run.lr", "run.min_lr"):
                try:
                    rate = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid {name}") from exc
                if (isinstance(value, bool) or not math.isfinite(rate)
                        or rate < 0 or (key == "lr" and rate == 0)):
                    raise ValueError(f"Invalid {name}")
                args.extend(("--" + key, str(rate)))
            elif name == "run.scheduler":
                # The graph runner uses ARModel.configure_optimizers directly.
                # train_model's --scheduler flag selects a different, multi-stage API.
                if value != "cosine":
                    raise ValueError("Graph experiments support run.scheduler: cosine")
            elif key in OPTIONS[section]:
                if type(value) not in (str, int):
                    raise ValueError(f"{name} requires a string or integer")
                if name in ("data.config_path", "data.windows_file", "run.study_dir"):
                    value = input_path(value)
                for flag in OPTIONS[section][key].split():
                    args.extend((flag, str(value)))
            else:
                raise ValueError(f"Unknown experiment setting {name}")
    return args


def launch_experiments(path, cpus, module, overrides):
    """Run each case to completion in the same allocation using a fresh torchrun."""
    settings = read_experiment(path)
    selection = take_run_selection(settings)
    cases = [[]]
    if selection == "all":
        backends = HALO_BACKENDS
        # A one-GPU study uses the original model and has no halo exchange.
        if (
            settings.get("data", {}).get("windows_file")
            and os.getenv("SLURM_GPUS_ON_NODE") == "1"
            and settings.get("run", {}).get("impl", "auto") != "parallel"
        ):
            backends = HALO_BACKENDS[:1]
        cases = [
            ["--architecture", architecture, "--halo-backend", backend]
            for architecture, backend in product(comparison_models(settings), backends)
        ]

    # Read the user's YAML and any base files once for the entire job.
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "experiment.yaml"
        snapshot.write_text(yaml.safe_dump(settings))
        launcher = Path(__file__).with_name("cpu_affinity.py")
        command = [
            sys.executable, str(launcher), cpus, module, "--experiment", str(snapshot)
        ]
        for index, case in enumerate(cases, start=1):
            print(f"Run {index}/{len(cases)} | {module} | {path}", *case, flush=True)
            subprocess.run([*command, *overrides, *case], check=True)


if __name__ == "__main__":
    try:
        launch_experiments(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
