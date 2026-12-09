"""Graphs built on first use from a fixed recipe instead of shipped with the data.

    python -m neural_lam.known_graphs CONFIG_PATH GRAPH
"""

# Standard library
import os
import sys

RECIPES = {
    # 3-level cluster mesh on the 1° grid with the node counts of the paper's
    # 0.25° mesh (33,772 / 8,390 / 2,076 against 33,777 / 8,409 / 2,088): the
    # default graph, so the paper's model runs at 1°
    "global_cluster_paper_1deg": [
        "--type", "cluster", "--levels", "3",
        "--grid_to_first_mesh_refinement", "1.2537",
        "--mesh_refinement_factor", "4.0167",
    ],
}


def ensure(config_path, name):
    """Build graph `name` next to the data if it has a recipe and is missing."""
    if name not in RECIPES or config_path is None:
        return
    # First-party
    from .config import load_config_and_datastores
    from .create_global_graph import cli

    _, datastore, *_ = load_config_and_datastores(config_path=config_path)
    if os.path.isdir(os.path.join(datastore.root_path, "graphs", name)):
        return
    print(f"Building graph {name} (first use)", flush=True)
    cli(["--config_path", config_path, "--name", name, *RECIPES[name]])


if __name__ == "__main__":
    ensure(*sys.argv[1:3])
