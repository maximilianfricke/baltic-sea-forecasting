"""Full-slide figures for the presentation: one point per slide.

    python -m benchmarks.presentation OUT_DIR

Reads existing results (benchmark_results/...) and the 1° graph in
sample_data/. Every slide is a 16:9 PNG whose title states its point.
"""

# Standard library
import glob
import json
import os
import sys

# Third-party
import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# First-party
from benchmarks.report import load  # noqa: E402

OURS, OTHER, INK, MUTED, GRID = "#4f5b1a", "#9a9a90", "#1f1f1c", "#6b6b63", "#e4e4dc"
GPU_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical
WAVES = "WAVES"
NAMES = {
    "rcb": "Coordinate Bisection",
    "lon_bands": "Equal-Node Slices",
    "lon_bands_cost": "Equal-Load Slices",
    "per_layer_geo_rcb": "Per-Layer Quadrants",
    "per_layer_rcb": "Per-Layer Bisection",
    "mesh0_metis_unweighted": "Mesh-Anchored Graph Cut",
    "mesh0_metis": "Mesh-Anchored Graph Cut",
    "chunks": "Index Chunks",
    "model_bands": WAVES,
    "model_refined": f"{WAVES} + SURF",
}
R = "benchmark_results"
GRAPH = ("sample_data/global_ocean_1.yaml", "global_cluster_paper_1deg")
COST = "neural_lam/graph_viewer/weights/paper_model_cluster_3level.json"


def slide(title, subtitle=""):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18})
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("white")
    size = min(36, 36 * 48 / len(title))  # about 48 characters fit at 36 pt
    fig.text(0.05, 0.9, title, fontsize=size, weight="bold", color=INK)
    if subtitle:
        fig.text(0.05, 0.835, subtitle, fontsize=20, color=MUTED)
    return fig


def note(fig, text):
    fig.text(0.05, 0.035, text, fontsize=13, color=MUTED)


def clean(ax, grid="x"):
    for side in ("top", "right", "left" if grid == "x" else "bottom"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID)
        ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=15)


def ink_labels(ax, axis="y", size=None):
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for label in labels:
        label.set_color(INK)
        if size:
            label.set_fontsize(size)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=120, facecolor="white")
    plt.close(fig)


def text_slide(out, name, title, lines, subtitle=""):
    fig = slide(title, subtitle)
    for i, line in enumerate(lines):
        fig.text(0.07, 0.7 - i * 0.085, line, fontsize=24, color=INK)
    save(fig, out, name)


# --- data -------------------------------------------------------------------

def rows():
    studies = [os.path.join(R, s) for s in (
        "scaling-1deg", "scaling-1gpu", "scaling-025", "capacity",
        "settings-1deg", "settings-extra", "transformer")]
    return load(studies)


def row(rs, study, case, strategy):
    return rs[(study, case, strategy)]


def owners(case_dir, strategy, graph):
    from neural_lam.graph_viewer.partition import load_owner_file
    path = glob.glob(os.path.join(R, case_dir, "*", f"*-{strategy}-rep1.json.owners.npz"))[0]
    return load_owner_file(path, graph)[0]


def per_gpu_work(graph, model, own, k):
    """Modelled work per GPU and per edge set (uses x weighted work)."""
    from neural_lam.graph_viewer.step_model import _work
    per_set = {es.name: model.uses[es.name] * _work(model, es, own[es.dst], k)
               for es in graph.edge_sets}
    return per_set, sum(per_set.values())


# --- slides -----------------------------------------------------------------

WARN = "#b06a3b"  # busiest GPU / waiting
PAPER = "partitioning/paper-model-1deg-paper-mesh"  # baseline job with fit and owners


def summary_10330():
    return json.load(open(glob.glob(os.path.join(R, PAPER, "*", "summary.json"))[0]))


def map_layer(ax, layer, own, size, labels=True):
    ll = layer.lon_lat
    for g in range(4):
        m = own == g
        ax.scatter(ll[m, 0], ll[m, 1], s=size, color=GPU_COLOURS[g], linewidths=0,
                   rasterized=True)
        if labels and m.any():
            c = np.median(ll[m], axis=0)
            ax.text(c[0], c[1], f"GPU {g + 1}", ha="center", va="center", fontsize=13,
                    weight="bold", color=INK,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-80, 90)
    ax.set_aspect("equal")
    ax.axis("off")


def layer_imbalance(graph, model, own, layer_index):
    """Busiest GPU's modelled work in one layer relative to the mean."""
    from neural_lam.graph_viewer.step_model import _work
    w = sum(model.uses[es.name] * _work(model, es, own[es.dst], 4)
            for es in graph.edge_sets if es.dst == layer_index)
    return w.max() / w.mean() - 1


def s02_problem(out, rs):
    fig = slide("One GPU cannot train even 40% of the paper's model",
                "Hidden size (features per mesh node) on one GTX 1080 Ti (11 GB), 1° ocean data")
    ax = fig.add_axes([0.3, 0.2, 0.6, 0.52])
    bars = [("Trains on one GPU", 64, OURS), ("Out of memory on one GPU", 96, WARN),
            ("Paper's model", 256, OTHER)]
    for y, (label, v, c) in zip((2, 1, 0), bars):
        ax.barh(y, v, height=0.55, color=c)
        ax.text(v + 4, y, f"{v}", va="center", fontsize=24, color=INK)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([b[0] for b in bars])
    ax.set_xlim(0, 290)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    ink_labels(ax, size=21)
    note(fig, "Hidden sizes tested in steps of 32: 64 trains, 96 runs out of memory. "
              "At 0.25° not even 64 fits on one GPU.")
    save(fig, out, "02-problem.png")


def s04_framework(out):
    fig = slide("Each GPU owns part of the graph and updates only its own nodes",
                "Neighbours on another GPU arrive as copies (halo copies) before each layer")
    ax = fig.add_axes([0.04, 0.1, 0.92, 0.68])
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.8, 8)
    ax.axis("off")
    for x0, c, name in ((0.4, GPU_COLOURS[0], "GPU 1"), (8.6, GPU_COLOURS[1], "GPU 2")):
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x0, 0.6), 7.0, 6.6, boxstyle="round,pad=0.1", facecolor="#f4f4ef",
            edgecolor="none"))
        ax.text(x0 + 3.5, 7.45, name, ha="center", fontsize=24, weight="bold", color=c)
    a = {"a1": (1.6, 5.5), "a2": (3.2, 3.2), "a3": (1.8, 1.6), "a4": (5.6, 5.4), "a5": (5.8, 2.2)}
    b = {"b1": (10.4, 5.0), "b2": (10.2, 2.0), "b3": (13.0, 3.6), "b4": (14.6, 5.8)}
    edges = [("a1", "a2"), ("a2", "a3"), ("a2", "a4"), ("a2", "a5"), ("a4", "a5"),
             ("b1", "b3"), ("b2", "b3"), ("b3", "b4"), ("b1", "b2")]
    pts = {**a, **b}
    for u, v in edges:
        col = GPU_COLOURS[0] if u.startswith("a") else GPU_COLOURS[1]
        ax.plot(*zip(pts[u], pts[v]), color=col, alpha=0.45, linewidth=2)
    # Cut edges a4 -> b1 and a5 -> b2 become halo copies on GPU 2; b1 -> a4 on GPU 1
    halos_on_2 = {"a4": (9.3, 5.6), "a5": (9.3, 2.6)}
    for src, h in halos_on_2.items():
        ax.add_patch(matplotlib.patches.FancyArrowPatch(
            pts[src], h, arrowstyle="-|>", mutation_scale=22, color=MUTED,
            linestyle=(0, (4, 3)), linewidth=2, connectionstyle="arc3,rad=-0.25"))
        ax.scatter(*h, s=420, facecolors="white", edgecolors=GPU_COLOURS[0],
                   linewidths=3, zorder=4)
    ax.plot(*zip(halos_on_2["a4"], pts["b1"]), color=GPU_COLOURS[1], linewidth=2.5)
    ax.plot(*zip(halos_on_2["a5"], pts["b2"]), color=GPU_COLOURS[1], linewidth=2.5)
    h1 = (7.1, 4.4)
    ax.add_patch(matplotlib.patches.FancyArrowPatch(
        pts["b1"], h1, arrowstyle="-|>", mutation_scale=22, color=MUTED,
        linestyle=(0, (4, 3)), linewidth=2, connectionstyle="arc3,rad=-0.25"))
    ax.scatter(*h1, s=420, facecolors="white", edgecolors=GPU_COLOURS[1], linewidths=3, zorder=4)
    ax.plot(*zip(h1, pts["a4"]), color=GPU_COLOURS[0], linewidth=2.5)
    for k, (x, y) in pts.items():
        ax.scatter(x, y, s=420, color=GPU_COLOURS[0] if k.startswith("a") else GPU_COLOURS[1],
                   edgecolors="white", linewidths=2, zorder=5)
    ax.text(8.0, 7.0, "copies", ha="center", fontsize=17, color=MUTED, style="italic")
    # legend
    ax.scatter(1.0, -0.35, s=300, color=INK)
    ax.text(1.35, -0.35, "node owned by this GPU", va="center", fontsize=17, color=INK)
    ax.scatter(6.4, -0.35, s=300, facecolors="white", edgecolors=INK, linewidths=3)
    ax.text(6.75, -0.35, "halo copy of a neighbour on the other GPU, refreshed before every layer",
            va="center", fontsize=17, color=INK)
    note(fig, "Each layer: exchange halo copies → compute messages into own nodes → update own "
              "nodes. Matches one GPU to round-off (float64 errors < 2e-13).")
    save(fig, out, "04-framework.png")


def s05_first_split(out, graph):
    fig = slide("A natural first split: the same number of ocean cells per GPU",
                "Coordinate Bisection: halve the ocean grid along its longest axis, twice")
    own = owners(PAPER, "rcb", graph)[0]
    ax = fig.add_axes([0.12, 0.08, 0.76, 0.72])
    map_layer(ax, graph.layers[0], own, 2.4)
    counts = np.bincount(own, minlength=4)
    fig.text(0.5, 0.1, f"{counts.min():,}–{counts.max():,} ocean cells per GPU",
             ha="center", fontsize=22, color=INK)
    note(fig, "Paper's model at 1°: 42,348 ocean cells. Mesh nodes (44,238 on three levels) go "
              "to the GPU whose cells they lie over.")
    save(fig, out, "05-first-split.png")


def s06_imbalance(out, graph, model):
    fig = slide("Equal ocean cells, unequal work: one GPU gets 10% more",
                "Coordinate Bisection, paper's model: each GPU's share of grid cells and of the "
                "modelled work (100% = even)")
    own = owners(PAPER, "rcb", graph)
    _, total = per_gpu_work(graph, model, own, 4)
    cells = np.bincount(own[0], minlength=4)
    ax = fig.add_axes([0.1, 0.15, 0.82, 0.58])
    x = np.arange(4)
    c_pct, w_pct = 100 * cells / cells.mean(), 100 * total / total.mean()
    ax.bar(x - 0.2, c_pct, width=0.38, color=OTHER, label="ocean cells")
    ax.bar(x + 0.2, w_pct, width=0.38,
           color=[WARN if v == w_pct.max() else "#c9a184" for v in w_pct], label="work")
    for xi, cv, wv in zip(x, c_pct, w_pct):
        ax.text(xi - 0.2, cv + 1.5, f"{cv:.0f}%", ha="center", fontsize=16, color=INK)
        ax.text(xi + 0.2, wv + 1.5, f"{wv:.0f}%", ha="center", fontsize=16, color=INK,
                weight="bold" if wv == w_pct.max() else "normal")
    ax.axhline(100, color=INK, linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=19)
    ink_labels(ax, "x")
    ax.set_ylim(0, 125)
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=18, loc="upper right", ncol=2)
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    note(fig, "98% of the work is in the mesh layers, and the mesh is not spread over the ocean "
              "like the grid cells. Every layer waits for its busiest GPU.")
    save(fig, out, "06-imbalance.png")


def _layer_table(fig, row_label, values, y=0.13):
    cols = ["Grid → mesh", "Mesh 0", "Mesh 1", "Mesh 2", "Up", "Down", "Mesh → grid"]
    fig.add_artist(plt.Line2D([0.05, 0.95], [y + 0.075, y + 0.075], color=GRID,
                              transform=fig.transFigure))
    fig.text(0.05, y + 0.035, "layer", fontsize=15, color=MUTED)
    fig.text(0.05, y - 0.02, row_label, fontsize=15, color=MUTED)
    for i, (c, v) in enumerate(zip(cols, values)):
        x = 0.4 + i * 0.085
        fig.text(x, y + 0.035, c, fontsize=14, weight="bold", color=INK, ha="center")
        fig.text(x, y - 0.02, v, fontsize=15, color=INK, ha="center")


def s07_span(out, graph, model):
    fig = slide("Span: every layer waits for its slowest GPU", "")
    fig.text(0.05, 0.7, r"$work(\mathrm{gpu, layer}) = e_{\mathrm{layer}} \cdot \#\mathrm{edges} "
             r"+ v_{\mathrm{layer}} \cdot \#\mathrm{nodes}$", fontsize=26, color=INK)
    fig.text(0.05, 0.62, "#edges: edges of the layer that end at this GPU's nodes\n"
             "e, v: cost of the layer's networks per edge and per node (mesh edge = 1)",
             fontsize=15, color=MUTED, va="top")
    fig.text(0.05, 0.43, r"$span = \sum_{\mathrm{layer}}\ passes(\mathrm{layer}) \times "
             r"\max_{\mathrm{gpu}}\ work(\mathrm{gpu, layer})$", fontsize=26, color=INK)
    fig.text(0.05, 0.33, "weighted edge updates per step on the slowest path",
             fontsize=17, color=MUTED)
    own = owners(PAPER, "rcb", graph)
    per_set, _ = per_gpu_work(graph, model, own, 4)
    w = per_set["m2m 0"] / model.uses["m2m 0"] / 1e3
    ax = fig.add_axes([0.66, 0.3, 0.3, 0.45])
    hi = w.max()
    for g, v in enumerate(w):
        ax.bar(g, v, width=0.65, color=OURS if v == hi else OTHER)
        if v < hi:
            ax.add_patch(plt.Rectangle((g - 0.325, v), 0.65, hi - v, fill=False,
                                       linestyle="--", edgecolor=MUTED))
    ax.axhline(hi, color=OURS, linewidth=1.5)
    ax.axhline(w.mean(), color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(3.45, hi, " max", va="center", fontsize=15, color=OURS, weight="bold")
    ax.text(3.45, w.mean(), " mean", va="center", fontsize=15, color=MUTED)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=14)
    ax.set_yticks([])
    ax.set_ylim(0, hi * 1.08)
    ax.set_title("work in mesh level 0 (dashed: waiting)", fontsize=15, color=INK)
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    _layer_table(fig, "passes per step  (e)",
                 [f"{int(model.uses[k])}  ({model.work_weights(k)[0]:.2f})" for k in
                  ("g2m", "m2m 0", "m2m 1", "m2m 2", "up 0->1", "down 1->0", "m2g")])
    save(fig, out, "07-span.png")


def s08_halo(out, model):
    fig = slide("Halo traffic: copies the busiest GPU receives", "")
    fig.text(0.05, 0.7, r"$halo(\mathrm{gpu, layer}) = \#\mathrm{remote\ senders}$",
             fontsize=26, color=INK)
    fig.text(0.05, 0.62, "nodes on other GPUs with an edge of the layer into this GPU,\n"
             "each counted once", fontsize=15, color=MUTED, va="top")
    fig.text(0.05, 0.43, r"$traffic = \max_{\mathrm{gpu}} \sum_{\mathrm{layer}}\ exchanges"
             r"(\mathrm{layer}) \times halo(\mathrm{gpu, layer})$", fontsize=26, color=INK)
    fig.text(0.05, 0.33, "node copies per step", fontsize=17, color=MUTED)
    ax = fig.add_axes([0.66, 0.27, 0.3, 0.5])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    for x0, name in ((0.2, "GPU A"), (5.6, "GPU B")):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x0, 0.5), 4.2, 8.2,
                     boxstyle="round,pad=0.1", facecolor="#f2f3ec", edgecolor="none"))
        ax.text(x0 + 2.1, 9.3, name, ha="center", fontsize=17, weight="bold", color=INK)
    s1, s2, r0 = (3.2, 6.6), (3.2, 2.4), (1.2, 4.5)
    t1, t2, t3 = (7.0, 7.6), (7.0, 5.2), (7.0, 1.6)
    for u, v in ((r0, s1), (r0, s2)):
        ax.annotate("", v, u, arrowprops=dict(arrowstyle="-|>", color=OTHER))
    for u, v in ((s1, t1), (s1, t2), (s2, t3)):
        ax.annotate("", v, u, arrowprops=dict(arrowstyle="-|>", color=OURS, linewidth=2.5))
    for p in (r0, t1, t2, t3):
        ax.scatter(*p, s=380, facecolors="white", edgecolors=OTHER, linewidths=2.5, zorder=3)
    for p in (s1, s2):
        ax.scatter(*p, s=420, color=OURS, zorder=3)
    ax.text(7.8, -0.4, "halo(B) = 2", fontsize=18, color=OURS, ha="center", style="italic")
    ax.text(2.3, -0.4, "a sender counts once,\neven with two edges", fontsize=12,
            color=MUTED, ha="center", va="center")
    _layer_table(fig, "exchanges per step",
                 [f"{int(model.exchanges[k])}" for k in
                  ("g2m", "m2m 0", "m2m 1", "m2m 2", "up 0->1", "down 1->0", "m2g")])
    save(fig, out, "08-halo.png")


def s09_combination(out):
    sm = summary_10330()
    f, st = sm["fit"], sm["strategies"]
    fig = slide("Step time = fixed cost + span + halo traffic; span dominates",
                f"Fitted on 18 measured partitions of the paper's model on 4 GPUs "
                f"(R² = {f['r2']:.2f})")
    fig.text(0.05, 0.7, rf"$time \approx {f['constant_ms']:.0f}\ \mathrm{{ms}} + "
             rf"{f['span_us']:.2f}\ \mu s \times span + {f['traffic_us']:.2f}\ \mu s "
             rf"\times traffic$", fontsize=28, color=INK)
    ax = fig.add_axes([0.25, 0.15, 0.68, 0.42])
    parts = []
    for k in ("rcb", "model_bands"):
        v = st[k]
        parts.append((NAMES[k], f["constant_ms"], f["span_us"] * v["span"] / 1e3,
                      f["traffic_us"] * v["traffic"] / 1e3))
    for y, (name, c, sp, tr) in zip((1, 0), parts):
        ax.barh(y, c, height=0.5, color="#d8d8d0")
        ax.barh(y, sp, left=c, height=0.5, color=OURS if y == 0 else OTHER)
        ax.barh(y, tr, left=c + sp, height=0.5, color=WARN)
        ax.text(c / 2, y, "fixed", ha="center", va="center", fontsize=15, color=INK)
        ax.text(c + sp / 2, y, f"span {sp:.0f} ms", ha="center", va="center",
                fontsize=17, color="white", weight="bold")
        ax.text(c + sp + tr + 8, y, f"traffic {tr:.1f} ms  →  {c + sp + tr:.0f} ms",
                va="center", fontsize=17, color=INK)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([p[0] for p in parts])
    ink_labels(ax, size=19)
    ax.set_xlim(0, 1000)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    note(fig, "Predicted step times. Halo traffic only matters when it is extreme "
              "(Index Chunks: 125 ms).")
    save(fig, out, "09-combination.png")


def s10_prediction(out):
    sm = summary_10330()
    st = sm["strategies"]
    keys = list(st)
    X = np.array([[1, st[k]["span"] / 1e3, st[k]["traffic"] / 1e3] for k in keys])
    t = np.array([st[k]["time_ms"] for k in keys])
    syn = np.array([k.startswith("syn_") for k in keys])
    c, *_ = np.linalg.lstsq(X[syn], t[syn], rcond=None)
    pred = X @ c
    err = t[~syn] - pred[~syn]
    fig = slide("Fitted only on artificial partitions, the model predicts real ones",
                f"Fit on 7 deliberately skewed or scrambled partitions; predict 11 real "
                f"strategies (error {np.sqrt((err ** 2).mean()):.1f} ms on average)")
    ax = fig.add_axes([0.3, 0.13, 0.42, 0.64])
    lo, hi = min(t.min(), pred.min()) - 15, max(t.max(), pred.max()) + 15
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.5)
    ax.scatter(pred[syn], t[syn], s=130, facecolors="white", edgecolors=OTHER, linewidths=2,
               zorder=3, label="used for the fit (artificial)")
    ax.scatter(pred[~syn], t[~syn], s=150, color=OTHER, edgecolors="white", linewidths=2,
               zorder=3, label="predicted (real strategies)")
    i = keys.index("model_bands")
    ax.scatter(pred[i], t[i], s=170, color=OURS, edgecolors="white", linewidths=2, zorder=4)
    for k, dx, dy in (("model_bands", 14, -26), ("rcb", 16, -14), ("chunks", -16, 6)):
        j = keys.index(k)
        ax.annotate(NAMES[k], (pred[j], t[j]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=17, color=OURS if k == "model_bands" else INK,
                    ha="left" if dx > 0 else "right",
                    weight="bold" if k == "model_bands" else "normal")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted (ms per step)", fontsize=17, color=MUTED)
    ax.set_ylabel("Measured (ms per step)", fontsize=17, color=MUTED)
    ax.legend(frameon=False, fontsize=15, loc="upper left")
    clean(ax, grid="both")
    ax.spines["left"].set_visible(True)
    note(fig, f"Largest error {abs(err).max():.0f} ms (Mesh-Anchored Graph Cut). "
              "Fitting on all 18 gives R² 0.98.")
    save(fig, out, "10-prediction.png")


def s11_waves(out, graph):
    sm = summary_10330()
    f, st = sm["fit"], sm["strategies"]

    def pred(k):
        return f["constant_ms"] + f["span_us"] * st[k]["span"] / 1e3 + f["traffic_us"] * st[k]["traffic"] / 1e3

    floor = f["constant_ms"] + f["span_us"] * st["rcb"]["span_ideal"] / 1e3 + f["traffic_us"] * min(
        v["traffic"] for v in st.values()) / 1e3
    fig = slide(f"{WAVES}: balance measured work, then let the model move the borders",
                "Predicted step time of each partition (paper's model, 4 GPUs)")
    stages = [("rcb", "Coordinate Bisection", "equal ocean cells"),
              ("lon_bands_cost", "Equal-Load Slices", "1. equal measured work,\none border set"),
              ("model_bands", WAVES, "2. move each layer's borders\nwhile predicted time falls")]
    for i, (k, name, how) in enumerate(stages):
        ax = fig.add_axes([0.03 + i * 0.33, 0.4, 0.3, 0.36])
        map_layer(ax, graph.layers[0], owners(PAPER, k, graph)[0], 0.8, labels=False)
        col = OURS if k == "model_bands" else INK
        fig.text(0.03 + i * 0.33, 0.74, name, fontsize=22, weight="bold", color=col)
        fig.text(0.03 + i * 0.33, 0.39, how, fontsize=16, color=MUTED, va="top")
        fig.text(0.03 + i * 0.33, 0.2, f"{pred(k):.0f} ms", fontsize=30, color=col,
                 weight="bold")
        if i < 2:
            fig.text(0.33 + i * 0.33, 0.58, "→", fontsize=36, color=MUTED, ha="center",
                     va="center")
    note(fig, f"Best any partition could do under the model: {floor:.0f} ms. "
              "Grid cells shown; WAVES takes about 5 s to compute.")
    save(fig, out, "11-waves.png")


def s12_layers(out, graph, model):
    fig = slide(f"{WAVES} balances every layer; Coordinate Bisection only the grid",
                "Nodes of three layers coloured by owning GPU, with each layer's busiest GPU "
                "against the mean")
    cols = [(0, "Ocean grid", 0.6), (1, "Mesh level 0", 2.5), (2, "Mesh level 1", 7)]
    for r, k in enumerate(("rcb", "model_bands")):
        own = owners(PAPER, k, graph)
        fig.text(0.02, 0.62 - r * 0.36, NAMES[k], fontsize=20, weight="bold",
                 color=OURS if k == "model_bands" else INK, rotation=90, va="center")
        for c, (li, title, size) in enumerate(cols):
            ax = fig.add_axes([0.06 + c * 0.315, 0.45 - r * 0.36, 0.3, 0.33])
            map_layer(ax, graph.layers[li], own[li], size, labels=False)
            if r == 0:
                ax.set_title(title, fontsize=18, color=INK)
            imb = layer_imbalance(graph, model, own, li)
            ax.text(0, -95, f"busiest GPU: {100 * imb:+.1f}% work", ha="center",
                    fontsize=16, color=WARN if imb > 0.05 else OURS,
                    weight="bold")
    note(fig, "Coordinate Bisection gives the mesh the grid's borders, so the mesh is "
              "unbalanced; WAVES sets each layer's borders from its own work.")
    save(fig, out, "12-layers.png")


def s13_result(out, rs):
    rcb = row(rs, "scaling-1deg", "w256-4gpu", "rcb")
    wav = row(rs, "scaling-1deg", "w256-4gpu", "model_bands")
    fig = slide(f"{WAVES} trains 10% faster and balances memory almost perfectly",
                "Paper's model, 1°, 4 GPUs")
    ax = fig.add_axes([0.07, 0.15, 0.36, 0.58])
    ax.bar([0, 1], [rcb["median"], wav["median"]], width=0.55, color=[OTHER, OURS])
    for x, v in ((0, rcb["median"]), (1, wav["median"])):
        ax.text(x, v + 12, f"{v:.0f} ms", ha="center", fontsize=22, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([NAMES["rcb"], WAVES], fontsize=17)
    ink_labels(ax, "x")
    ax.set_ylim(0, rcb["median"] * 1.18)
    ax.set_yticks([])
    ax.set_title("Time per training step", fontsize=20, color=MUTED, loc="left")
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax2 = fig.add_axes([0.53, 0.15, 0.42, 0.58])
    peaks = {}
    for k in ("rcb", "model_bands"):
        f = glob.glob(os.path.join(R, "scaling-1deg/w256-4gpu/*", f"*-{k}-rep1.json"))[0]
        peaks[k] = json.load(open(f))["peak_gib_per_rank"]
    for i, k in enumerate(("rcb", "model_bands")):
        x = np.arange(4) + i * 5
        ax2.bar(x, peaks[k], width=0.8, color=OURS if k == "model_bands" else OTHER)
        ax2.text(x.mean(), max(peaks[k]) + 0.25,
                 f"{min(peaks[k]):.2f}–{max(peaks[k]):.2f} GiB", ha="center",
                 fontsize=18, color=INK)
    ax2.set_xticks([1.5, 6.5])
    ax2.set_xticklabels([NAMES["rcb"], WAVES], fontsize=17)
    ink_labels(ax2, "x")
    ax2.set_ylim(0, 9.8)
    ax2.set_yticks([])
    ax2.set_title("Peak memory, one bar per GPU", fontsize=20, color=MUTED, loc="left")
    clean(ax2, grid=None)
    ax2.spines["left"].set_visible(False)
    note(fig, "Median of 3 interleaved runs each; same total work, same total memory.")
    save(fig, out, "13-result.png")


def s14_waiting(out):
    fig = slide("With Coordinate Bisection, three GPUs wait for the fourth",
                "Each GPU's time per step: computing vs. inside communication (mostly waiting)")
    ax = fig.add_axes([0.08, 0.15, 0.86, 0.58])
    for i, k in enumerate(("rcb", "model_bands")):
        comp, comm = [], []
        for g in range(4):
            p = json.load(open(glob.glob(os.path.join(
                R, "breakdown/bd-w256-4gpu/*", f"*-{k}-rep1.json.profile-rank{g}.json"))[0]))
            comp.append(p["matrix multiply"] + p["other kernels"])
            comm.append(p["communication (NCCL, incl. waiting)"])
        x = np.arange(4) + i * 5
        ax.bar(x, comp, width=0.75, color=OURS if k == "model_bands" else OTHER,
               label="computing" if i == 1 else None)
        ax.bar(x, comm, bottom=comp, width=0.75, color=WARN,
               label="communication and waiting" if i == 1 else None)
        for xi, a, b in zip(x, comp, comm):
            ax.text(xi, a + b + 10, f"{b:.0f}", ha="center", fontsize=14, color=INK)
        ax.text(x.mean(), -95, NAMES[k], ha="center", fontsize=19,
                color=OURS if k == "model_bands" else INK, weight="bold")
    ax.set_xticks(list(range(4)) + list(range(5, 9)))
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)] * 2, fontsize=14)
    ax.set_ylabel("ms of GPU time per step", fontsize=15, color=MUTED)
    ax.legend(frameon=False, fontsize=17, loc="upper right")
    clean(ax, grid="y")
    note(fig, "Paper's model, 1°, 4 GPUs; GPU kernel time over 5 profiled steps. Numbers: ms in "
              "communication. The busiest GPU (GPU 1) waits least.")
    save(fig, out, "14-waiting.png")


def s15_strategies(out, rs):
    fig = slide(f"{WAVES} is at least as fast as every other strategy",
                "Paper's model, 1°, 4 GPUs, time per training step")
    keys = ["model_refined", "model_bands", "per_layer_geo_rcb", "mesh0_metis_unweighted",
            "per_layer_rcb", "rcb"]
    vals = [row(rs, "scaling-1deg", "w256-4gpu", k)["median"] for k in keys]
    order = np.argsort(vals)
    ax = fig.add_axes([0.3, 0.12, 0.62, 0.64])
    for y, i in enumerate(order[::-1]):
        k = keys[i]
        ax.barh(y, vals[i], height=0.6, color=OURS if k.startswith("model_") else OTHER)
        ax.text(vals[i] + 5, y, f"{vals[i]:.0f} ms", va="center", fontsize=18, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([NAMES[keys[i]] for i in order[::-1]])
    ax.set_xlim(0, 880)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    ink_labels(ax, size=19)
    note(fig, "The top four differ by less than the run-to-run variation (up to 5%). "
              "Index Chunks, the naive baseline, is 18% slower (backup).")
    save(fig, out, "15-strategies.png")


def s16_capacity(out):
    fig = slide("Four GPUs train a model with a five times larger hidden size",
                "Largest hidden size (features per mesh node) that trains at 1°")
    ax = fig.add_axes([0.12, 0.15, 0.8, 0.6])
    vals = [64, 128, 256, 320]
    ax.bar(range(4), vals, width=0.6, color=[OTHER, OTHER, OURS, OURS])
    for g, v in enumerate(vals):
        ax.text(g, v + 6, f"{v}", ha="center", fontsize=24, color=INK)
    ax.axhline(256, color=MUTED, linestyle="--", linewidth=1.5)
    ax.text(-0.45, 262, "paper's model (256)", fontsize=16, color=MUTED)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["1 GPU", "2 GPUs", "3 GPUs", "4 GPUs"], fontsize=20)
    ink_labels(ax, "x")
    ax.set_ylabel("hidden size", fontsize=17, color=MUTED)
    ax.set_ylim(0, 360)
    clean(ax, grid="y")
    note(fig, f"Tested in steps of 32 to 64. On 3 GPUs hidden size 256 fits only with {WAVES}: "
              "Coordinate Bisection's busiest GPU runs out of memory (its limit is 192).")
    save(fig, out, "16-capacity.png")


def s17_scaling(out, rs):
    fig = slide("4 GPUs make a training step 3× shorter, communication included",
                "Hidden size 64 (fits on one GPU), measured time per step: GPU compute and "
                "the rest")
    cases = [("breakdown-1gpu/bd-w64-1gpu", "rcb", 1, None),
             ("breakdown-w64/bd-w64-2gpu", "model_bands", 2, "w64-2gpu"),
             ("breakdown-w64/bd-w64-4gpu", "model_bands", 4, "w64-4gpu")]
    t1 = row(rs, "scaling-1gpu", "w64-original", "original")["median"]
    ax = fig.add_axes([0.12, 0.15, 0.78, 0.6])
    for x, (path, k, g, case) in enumerate(cases):
        comp = []
        for f in glob.glob(os.path.join(R, path, "*", f"*-{k}-rep1.json.profile-rank*.json")):
            p = json.load(open(f))
            comp.append(p["matrix multiply"] + p["other kernels"])
        t = t1 if g == 1 else row(rs, "scaling-1deg", case, "model_bands")["median"]
        a = min(np.mean(comp), t)
        ax.bar(x, a, width=0.55, color=OURS, label="GPU compute" if x == 0 else None)
        ax.bar(x, t - a, bottom=a, width=0.55, color=WARN,
               label="communication, waiting, overhead" if x == 0 else None)
        ax.text(x, t + 15, f"{t:.0f} ms" + (f"  ({t1 / t:.1f}× faster)" if g > 1 else ""),
                ha="center", fontsize=20, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1 GPU (original)", "2 GPUs", "4 GPUs"], fontsize=20)
    ink_labels(ax, "x")
    ax.set_ylabel("ms per training step", fontsize=16, color=MUTED)
    ax.set_ylim(0, t1 * 1.15)
    ax.legend(frameon=False, fontsize=18, loc="upper right")
    clean(ax, grid="y")
    note(fig, "Compute halves with each doubling of GPUs; on 4 GPUs a quarter of the step is "
              "the rest, mostly halo exchange.")
    save(fig, out, "17-scaling.png")


def s18_rollout(out, rs):
    fig = slide("7-step rollout training at 0.25° fits on four GPUs",
                "0.25° (675k ocean cells), paper's layers at half its hidden size (128), 4 GPUs")
    pts = [(1, row(rs, "scaling-025", "q128-4gpu", "model_refined")),
           (4, row(rs, "settings-extra", "q128-ar4", "model_refined")),
           (7, row(rs, "settings-extra", "q128-ar7", "model_refined"))]
    ax = fig.add_axes([0.12, 0.15, 0.78, 0.6])
    for x, (ar, r) in enumerate(pts):
        ax.bar(x, r["median"] / 1e3, width=0.55, color=OURS if ar == 7 else OTHER)
        ax.text(x, r["median"] / 1e3 + 0.12, f"{r['median'] / 1e3:.1f} s, {r['peak']:.1f} GiB",
                ha="center", fontsize=20, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1 step", "4 steps", "7 steps (as the paper)"], fontsize=20)
    ink_labels(ax, "x")
    ax.set_ylabel("seconds per training step", fontsize=16, color=MUTED)
    ax.set_ylim(0, 6)
    clean(ax, grid="y")
    note(fig, "Time grows linearly with rollout length; gradient checkpointing keeps memory almost "
              "flat. The full hidden size 256 does not fit at 0.25° in fp32.")
    save(fig, out, "18-rollout.png")


def s19_transformer(out, rs):
    in_ = row(rs, "scaling-1deg", "w256-4gpu", "model_bands")
    gt = row(rs, "transformer", "w256-4gpu", "model_bands")
    fig = slide(f"The Graph Transformer trains {in_['median'] / gt['median']:.1f}× faster "
                "with half the memory",
                "A small neural network per edge vs. projections per node and dot products per edge")
    for i, metric in enumerate(("median", "peak")):
        ax = fig.add_axes([0.08 + i * 0.47, 0.15, 0.38, 0.55])
        v = [in_[metric], gt[metric]]
        ax.bar([0, 1], v, width=0.55, color=[OTHER, OURS])
        for x, y in enumerate(v):
            ax.text(x, y * 1.03, f"{y:.0f} ms" if metric == "median" else f"{y:.1f} GiB",
                    ha="center", fontsize=22, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Interaction\nNetwork", "Graph\nTransformer"], fontsize=17)
        ink_labels(ax, "x")
        ax.set_yticks([])
        ax.set_ylim(0, max(v) * 1.2)
        ax.set_title("Time per training step" if i == 0 else "Peak memory per GPU",
                     fontsize=20, color=MUTED, loc="left")
        clean(ax, grid=None)
        ax.spines["left"].set_visible(False)
    note(fig, "Paper's hidden sizes, 1°, 4 GPUs, WAVES. In the mesh layers the transformer needs "
              "about 6× fewer multiply-adds. Speed only: forecast quality not compared.")
    save(fig, out, "19-transformer.png")


def s20_transformer_partition(out, rs):
    fig = slide("For the Graph Transformer, the partition barely matters",
                f"How much faster {WAVES} is than Coordinate Bisection (paper's hidden sizes, "
                "4 GPUs)")
    bars = []
    for study, name in (("scaling-1deg", "Interaction Network"), ("transformer", "Graph Transformer")):
        a = row(rs, study, "w256-4gpu", "rcb")["median"]
        b = row(rs, study, "w256-4gpu", "model_bands")["median"]
        bars.append((name, a / b - 1, a, b))
    ax = fig.add_axes([0.14, 0.17, 0.76, 0.56])
    for x, (name, g, a, b) in enumerate(bars):
        ax.bar(x, 100 * g, width=0.5, color=OURS if x == 0 else OTHER)
        ax.text(x, 100 * g + 0.3, f"{100 * g:.0f}% faster", ha="center", fontsize=24, color=INK)
        ax.text(x, -1.3, f"{a:.0f} → {b:.0f} ms", ha="center", fontsize=17, color=MUTED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([b[0] for b in bars], fontsize=20)
    ink_labels(ax, "x")
    ax.tick_params(axis="x", pad=34)
    ax.set_ylabel(f"speed-up of {WAVES} (%)", fontsize=17, color=MUTED)
    ax.set_ylim(0, 14)
    clean(ax, grid="y")
    note(fig, "The step-time model counts work per edge; the transformer's work is per node, "
              "so balancing edges buys less.")
    save(fig, out, "20-transformer-partition.png")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.graph import load_viewer_graph
    graph = load_viewer_graph(*GRAPH)
    model = CostModel.load(COST)
    rs = rows()
    text_slide(out, "01-title.png", "Training an ocean forecasting GNN on four GPUs",
               ["Graph-parallel Njord: partitioning, a step-time model and benchmarks",
                "", "DPHPC project, December 2026"])
    s02_problem(out, rs)
    text_slide(out, "03-setup.png", "Setup", [
        "Hardware: one node, 4× GTX 1080 Ti (11 GB each), fp32",
        "Model: Njord (Graph-EFM), 6 processor layers, as in the paper:",
        "    hidden size 256; grid and mesh-node embeddings 128; grid–mesh edges 32",
        "    (smaller models in the scaling runs shrink all four together)",
        "Graph: 3-level K-means cluster mesh (as in the paper), 44k mesh nodes;",
        "    ocean grid: 42k cells at 1°, 675k at 0.25°",
        "Measured: training step, each strategy 3× interleaved and shuffled;",
        "    median step time and peak memory per GPU"])
    s04_framework(out)
    s05_first_split(out, graph)
    s06_imbalance(out, graph, model)
    s07_span(out, graph, model)
    s08_halo(out, model)
    s09_combination(out)
    s10_prediction(out)
    s11_waves(out, graph)
    s12_layers(out, graph, model)
    s13_result(out, rs)
    s14_waiting(out)
    s15_strategies(out, rs)
    s16_capacity(out)
    s17_scaling(out, rs)
    s18_rollout(out, rs)
    s19_transformer(out, rs)
    s20_transformer_partition(out, rs)
    text_slide(out, "21-takeaways.png", "Takeaways", [
        "1. A step-time model (span + halo traffic) predicts training time; WAVES,",
        "    which minimises it, trains 10% faster with almost perfectly balanced memory.",
        "2. Four GPUs train a 5× larger hidden size; the speed-up is capped by communication.",
        "3. 7-step rollout training at 0.25° fits on four GPUs.",
        "4. The Graph Transformer trains 2.3× faster with half the memory;",
        "    for it, the partition barely matters."])


if __name__ == "__main__":
    main()
