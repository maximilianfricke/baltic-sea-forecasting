"""Synthetic partitions that vary balance and halo traffic independently, to
fit the step-time model on a graph (as the November study did at 1°):
cost-balanced longitude bands with a fraction of every layer's nodes moved
to a random GPU ("noise", more traffic), with shifted borders ("skew", one
GPU gets more work), and both.

    python -m benchmarks.partitioning.synthetic CONFIG GRAPH COST K OUT_DIR
"""

# Standard library
import os
import sys

# Third-party
import numpy as np

# First-party
from neural_lam.graph_viewer.costs import CostModel, node_weights
from neural_lam.graph_viewer.graph import load_viewer_graph
from neural_lam.graph_viewer.partition import LongitudeBands, _weighted_quantile
from neural_lam.graph_viewer.step_model import step_terms


def bands(xyz, weights, fractions):
    """Bands over all layers pooled; band i holds fractions[i] of the weight."""
    k = len(fractions)
    pooled, w = np.concatenate(xyz), np.concatenate(weights)
    lb = LongitudeBands(k).fit(pooled, w)
    shifted = lb._shift(np.arctan2(pooled[:, 1], pooled[:, 0]))
    lb.borders = np.array(
        [_weighted_quantile(shifted, w, q) for q in np.cumsum(fractions)[:-1]]
    )
    return [lb.assign(x) for x in xyz]


def noise(parts, fraction, k, seed):
    rng = np.random.default_rng(seed)
    out = []
    for p in parts:
        p = p.copy()
        idx = rng.choice(len(p), size=int(round(fraction * len(p))), replace=False)
        p[idx] = rng.integers(0, k, size=len(idx))
        out.append(p)
    return out


def main():
    config, graph_name, cost, k, out = sys.argv[1:6]
    k = int(k)
    os.makedirs(out, exist_ok=True)
    graph = load_viewer_graph(config, graph_name)
    model = CostModel.load(cost)
    xyz = [layer.xyz for layer in graph.layers]
    weights = node_weights(graph, model)
    even = [1 / k] * k

    def skew(s):
        return [(1 + s) / k] + [1 / k] * (k - 2) + [(1 - s) / k]

    candidates = {
        "syn_noise01": noise(bands(xyz, weights, even), 0.01, k, 1),
        "syn_noise03": noise(bands(xyz, weights, even), 0.03, k, 2),
        "syn_noise10": noise(bands(xyz, weights, even), 0.10, k, 3),
        "syn_noise30": noise(bands(xyz, weights, even), 0.30, k, 5),
        "syn_skew10": bands(xyz, weights, skew(0.10)),
        "syn_skew20": bands(xyz, weights, skew(0.20)),
        "syn_skew10_noise03": noise(bands(xyz, weights, skew(0.10)), 0.03, k, 4),
    }
    for name, parts in candidates.items():
        for p, x in zip(parts, xyz):
            assert len(p) == len(x) and np.bincount(p, minlength=k).min() > 0
        terms = step_terms(graph, parts, k, model)
        np.savez_compressed(
            os.path.join(out, f"{name}.npz"), world_size=k,
            grid=parts[0].astype(np.int16),
            **{f"mesh_{i}": p.astype(np.int16) for i, p in enumerate(parts[1:])},
        )
        print(f"{name:20s} span {terms.span / 1e3:9.1f}k (ideal "
              f"{terms.span_ideal / 1e3:.1f}k) traffic {terms.traffic:9.0f}")


if __name__ == "__main__":
    main()
