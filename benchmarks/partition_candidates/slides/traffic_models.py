"""Compare traffic terms for the step-time model on all 14 measured partitions.
Run from the viewer worktree:
    python traffic_models.py <cost.json> <parts_dir> <results_dir>"""
import glob
import itertools
import json
import sys

import numpy as np

from neural_lam.graph_viewer.costs import CostModel, partition_costs
from neural_lam.graph_viewer.graph import load_viewer_graph
from neural_lam.graph_viewer.partition import partition_layers

cost, pdir, rdir = sys.argv[1:4]
K = 4
BYTES = 2 * 256 * 4  # batch 2, hidden 256, fp32: bytes per node copy
g = load_viewer_graph("sample_data/global_ocean_1.yaml", "global_hierarchical_graph")
w = CostModel.load(cost)
xyz = [l.xyz for l in g.layers]


def load(path):
    z = np.load(path)
    return [z[n].astype(np.int64) for n in ("grid", "mesh_0", "mesh_1")]


parts = {"lon_bands": load(f"{pdir}/lon_bands_k4.npz"),
         "geographic": partition_layers(xyz, "per_layer_geo_rcb", K,
                                        layer_lon_lat=[l.lon_lat for l in g.layers])}
for f in ("metis", "rcb", "mtkahypar_km1", "chunks"):
    parts[f"nils_weighted_{f}"] = load(f"{pdir}/nils_weighted_{f}_k4.npz")
for t in ("noise01", "noise03", "noise10", "noise30", "skew10", "skew20",
          "skew10_noise03", "random"):
    parts[f"test_{t}"] = load(f"{pdir}/test_{t}_k4.npz")


def steps(jobs, keys):
    out = {}
    for j in jobs:
        for f in glob.glob(f"{rdir}/{j}/h256-4gpu-*-rep*.json"):
            k = f.split("h256-4gpu-")[1].rsplit("-rep", 1)[0]
            if k in keys:
                out.setdefault(k, []).extend(
                    r["compute_ms"] for r in json.load(open(f))["records"])
    return {k: np.mean(v) for k, v in out.items()}


old = [k for k in parts if not k.startswith("test_")]
new = [k for k in parts if k.startswith("test_")]
T = {**steps(["6088", "6104", "6116"], old), **steps(["6133"], new)}

feat = {}
for name, p in parts.items():
    c = partition_costs(g, p, K, w)
    span = sum(u * c.work[s].max() for s, u in c.uses.items())
    H = float(c.communication.max())          # busiest GPU, summed over layers
    Hsync = sum(w.exchanges[s] * c.halo[s].max() for s in c.halo)  # max per exchange
    msgs = 0.0      # busiest GPU's messages (peers with nonzero halo) per step
    msgs_g = np.zeros(K)
    largest = 0.0
    tcomm = 0.0      # ms, piecewise per-message cost from the NCCL probe
    tlin = 0.0       # ms, pure bandwidth part only (no latency floor)
    for es in g.edge_sets:
        x = w.exchanges[es.name]
        sp, dp = p[es.src][es.edge_index[0]], p[es.dst][es.edge_index[1]]
        cut = sp != dp
        pairs = np.unique(np.stack([es.edge_index[0, cut], dp[cut], sp[cut]]), axis=1)
        n = np.zeros((K, K))  # n[dst gpu, src gpu] = distinct remote senders
        np.add.at(n, (pairs[1], pairs[2]), 1)
        msgs_g += x * (n > 0).sum(axis=1)
        b = n * BYTES
        t_msg = np.where(n > 0, np.maximum(0.150, 0.066 + b / 11.5e6), 0.0)
        tcomm += 2 * x * t_msg.sum(axis=1).max()   # forward + backward
        tlin += 2 * x * (b / 11.5e6).sum(axis=1).max()
        largest = max(largest, n.max() * BYTES)
    feat[name] = dict(span=span / 1e3, H=H, Hsync=Hsync, msgs=msgs_g.max(),
                      largest_msg_kb=largest / 1e3, tcomm=tcomm, tlin=tlin)

print(f"{'partition':28s} {'time':>6s} {'span':>6s} {'H':>7s} {'Hsync':>7s} "
      f"{'msgs':>5s} {'largest msg':>11s}")
for k in parts:
    f = feat[k]
    print(f"{k:28s} {T[k]:6.1f} {f['span']:6.1f} {f['H']:7.0f} {f['Hsync']:7.0f} "
          f"{f['msgs']:5.0f} {f['largest_msg_kb']:9.0f} kB  tcomm {f['tcomm']:6.1f} ms")

MODELS = {
    "span + traffic (current)": lambda f: [f["span"], f["H"]],
    "span + log(traffic)": lambda f: [f["span"], np.log(f["H"])],
    "span + sqrt(traffic)": lambda f: [f["span"], np.sqrt(f["H"])],
    "span + per-exchange max traffic": lambda f: [f["span"], f["Hsync"]],
    "span + traffic + messages (alpha-beta)": lambda f: [f["span"], f["H"], f["msgs"]],
    "span + traffic + traffic^2": lambda f: [f["span"], f["H"], f["H"] ** 2],
    "span + probe curve (piecewise)": lambda f: [f["span"], f["tcomm"]],
    "span + probe bandwidth only": lambda f: [f["span"], f["tlin"]],
}


def design(keys, fn):
    return np.array([[1.0] + fn(feat[k]) for k in keys])


def fit(keys, fn):
    X = design(keys, fn)
    c, *_ = np.linalg.lstsq(X, np.array([T[k] for k in keys]), rcond=None)
    return c


def stats(keys, fn, coef):
    y = np.array([T[k] for k in keys])
    e = y - design(keys, fn) @ coef
    return 1 - e @ e / ((y - y.mean()) @ (y - y.mean())), np.sqrt(np.mean(e ** 2))


allk = old + new
print(f"\n{'model':40s} {'R2 new (fit 6)':>14s} {'RMS new':>8s} "
      f"{'LOO RMS (14)':>12s} {'R2 all (fit 14)':>15s}")
for name, fn in MODELS.items():
    c6 = fit(old, fn)
    r2n, rmsn = stats(new, fn, c6)
    loo = []
    for i, k in enumerate(allk):
        rest = allk[:i] + allk[i + 1:]
        c = fit(rest, fn)
        loo.append(T[k] - design([k], fn) @ c)
    r2a, _ = stats(allk, fn, fit(allk, fn))
    print(f"{name:40s} {r2n:14.3f} {rmsn:8.2f} "
          f"{np.sqrt(np.mean(np.square(loo))):12.2f} {r2a:15.3f}")
    if "current" in name or "probe" in name:
        print("   coefficients (fit 14):", np.round(fit(allk, fn), 6))
