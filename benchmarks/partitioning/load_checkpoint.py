"""Build main's model with a checkpoint's settings and load its weights
strictly: an empty difference means main builds the same architecture.

    python -m benchmarks.partitioning.load_checkpoint CKPT CONFIG [GRAPH]
"""

# Standard library
import sys

# Third-party
import torch

# First-party
from neural_lam.graph_parallel_run import build

# Settings that change the architecture or the input layout
SETTINGS = (
    "hidden_dim", "hidden_dim_grid", "hidden_dim_mesh_nodes", "hidden_dim_edge",
    "latent_dim", "processor_layers", "encoder_processor_layers",
    "prior_processor_layers", "hidden_layers", "mesh_aggr", "output_std",
    "prior_dist", "learn_prior", "num_past_forcing_steps",
    "num_future_forcing_steps", "num_past_atmosphere_steps",
    "num_future_atmosphere_steps", "use_atmosphere_g2m", "input_steps",
    "current_forcing_step", "current_atmosphere_step", "pred_residual",
)


def main():
    path, config = sys.argv[1:3]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    saved = ck["hyper_parameters"]["args"]
    saved = vars(saved) if hasattr(saved, "__dict__") else dict(saved)
    graph = sys.argv[3] if len(sys.argv) > 3 else saved["graph"]
    argv = ["--config_path", config, "--graph", graph, "--num_workers", "0"]
    for key in SETTINGS:
        value = saved.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            if value:  # plain on/off flags: off is the default
                argv.append(f"--{key}")
        else:
            argv += [f"--{key}", str(value)]
    print("settings:", " ".join(argv[4:]))
    model, _, _ = build(argv, "interaction_network")
    state = ck["state_dict"]
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    shapes = sorted(k for k in set(own) & set(state) if own[k].shape != state[k].shape)
    print(f"parameters: main {sum(p.numel() for p in model.parameters()):,}, "
          f"checkpoint {sum(t.numel() for t in state.values()):,}")
    print(f"missing in checkpoint: {len(missing)} {missing[:10]}")
    print(f"not in main's model: {len(unexpected)} {unexpected[:10]}")
    print(f"shape differences: {len(shapes)} {shapes[:10]}")
    if not (missing or unexpected or shapes):
        model.load_state_dict(state, strict=True)
        print("strict load OK: main builds the checkpoint's architecture")


if __name__ == "__main__":
    main()
