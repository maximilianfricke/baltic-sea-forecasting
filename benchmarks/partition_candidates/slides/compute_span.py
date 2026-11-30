"""span = sum over layers of passes(layer) * max over GPUs of work(gpu, layer)
for every measured partition (global_hierarchical_graph, k = 4).
Run from the viewer worktree. Usage: python compute_span.py <cost.json> <parts_dir> <nils_dir>"""
import sys

import numpy as np

from neural_lam.graph_viewer.costs import CostModel, node_weights, partition_costs
from neural_lam.graph_viewer.graph import load_viewer_graph
from neural_lam.graph_viewer.partition import partition_layers

cost, pdir, ndir = sys.argv[1:4]
K = 4
g = load_viewer_graph("sample_data/global_ocean_1.yaml", "global_hierarchical_graph")
w = CostModel.load(cost)
nw = node_weights(g, w)
xyz = [l.xyz for l in g.layers]


def load(path, key_k="world_size"):
    z = np.load(path)
    return [z["grid"].astype(np.int64), z["mesh_0"].astype(np.int64),
            z["mesh_1"].astype(np.int64)]


parts = {
    "lon_bands": load(f"{pdir}/lon_bands_k4.npz"),
    "geographic": partition_layers(xyz, "per_layer_geo_rcb", K,
                                   layer_lon_lat=[l.lon_lat for l in g.layers]),
}
for f in ("metis", "rcb", "mtkahypar_km1", "chunks"):
    parts[f"nils_weighted_{f}"] = load(f"{pdir}/nils_weighted_{f}_k4.npz")
for t in ("noise01", "noise03", "noise10", "noise30", "skew10", "skew20",
          "skew10_noise03", "random"):
    parts[f"test_{t}"] = load(f"{pdir}/test_{t}_k4.npz")

for name, p in parts.items():
    c = partition_costs(g, p, K, w)
    span = sum(u * c.work[s].max() for s, u in c.uses.items())
    mean = sum(u * c.work[s].mean() for s, u in c.uses.items())
    print(f"{name} {span:.1f} {mean:.3f} {c.slowdown:.4f} "
          f"{float(c.communication.max()):.0f}")
