"""Recompute a strategy with another cost model and count nodes whose GPU
differs from a saved owner file, plus both partitions' modelled terms.

    python -m benchmarks.partitioning.owners_diff CONFIG GRAPH STRATEGY COST OWNERS.npz
"""

# Standard library
import sys

# Third-party
import numpy as np

# First-party
from neural_lam.graph_viewer.costs import CostModel
from neural_lam.graph_viewer.graph import load_viewer_graph
from neural_lam.graph_viewer.partition import load_owner_file, partition_layers
from neural_lam.graph_viewer.step_model import step_terms


def main():
    config, graph_name, strategy, cost, saved = sys.argv[1:6]
    graph = load_viewer_graph(config, graph_name)
    model = CostModel.load(cost)
    old, k = load_owner_file(saved, graph)
    new = partition_layers([l.xyz for l in graph.layers], strategy, k,
                           graph=graph, cost_model=model)
    changed = [int((a != b).sum()) for a, b in zip(old, new)]
    sizes = [len(l) for l in graph.layers]
    print(f"{strategy}: nodes on another GPU per layer {changed} of {sizes}")
    for label, owners in (("saved", old), ("recomputed", new)):
        t = step_terms(graph, owners, k, model)
        print(f"  {label:10s} span {t.span / 1e3:9.1f}k traffic {t.traffic:8.0f} "
              f"modelled {t.time_ms:6.1f} ms")


if __name__ == "__main__":
    main()
