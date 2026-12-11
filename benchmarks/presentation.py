"""Full-slide figures for the presentation: one point per slide.

    python -m benchmarks.presentation OUT_DIR [DECK_PDF]

Reads existing results (benchmark_results/...) and the 1° graph in
sample_data/. Every slide is a 16:9 PNG (3840x2160) in OUT_DIR whose title
states its point, plus the same slide as SVG; all slides also go, in order, into one PDF deck
(default docs/benchmarks-presentation.pdf).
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
STYLE = "local_only/figures/slide-style"  # top bar and title background


BAR = None


def slide(title, subtitle=""):
    """A 16:9 slide with the SPCL/ETH top bar, a bold title and a subtitle."""
    global BAR
    plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "font.size": 18,
                         "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("white")
    if BAR is None and os.path.exists(STYLE + "/top-bar.png"):
        BAR = plt.imread(STYLE + "/top-bar.png")
    if BAR is not None:
        bar = fig.add_axes([0, 1 - 74 / 1080, 1, 74 / 1080])
        bar.imshow(BAR, aspect="auto", interpolation="none")
        bar.axis("off")
    size = min(40, 40 * 58 / len(title))  # about 58 characters fit at 40 pt (Calibri)
    fig.text(0.027, 0.855, title, fontsize=size, weight="bold", color="black")
    if subtitle:
        fig.text(0.027, 0.8, subtitle, fontsize=22, color=MUTED)
    return fig


def note(fig, text):
    fig.text(0.027, 0.03, text, fontsize=15, color=MUTED)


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


DPI = 240  # 16 x 9 inches -> 3840 x 2160 (4K); layout is in figure fractions
DECK = None  # PdfPages of the whole deck, open while main() runs
SAVED = []


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=DPI, facecolor="white")
    # Vector copy (sharp at any size; text as outlines, no font needed)
    fig.savefig(os.path.join(out, name[:-4] + ".svg"), dpi=DPI, facecolor="white")
    if DECK is not None:
        DECK.savefig(fig, dpi=DPI, facecolor="white")
    SAVED.append(name)
    plt.close(fig)


def text_slide(out, name, title, lines, subtitle=""):
    fig = slide(title, subtitle)
    for i, line in enumerate(lines):
        fig.text(0.05, 0.68 - i * 0.085, line, fontsize=26, color=INK)
    save(fig, out, name)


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
    fig = slide("One GTX 1080 Ti cannot train even 40% of the paper's model",
                "Hidden size: features per mesh node (paper: 256). Paper's 6-layer model "
                "on its mesh, 1° data, 11 GB GPU")
    ax = fig.add_axes([0.3, 0.2, 0.6, 0.5])
    bars = [("Trains on one GTX 1080 Ti", 64, OURS),
            ("Runs out of memory", 96, WARN), ("Paper's model", 256, OTHER)]
    for y, (label, v, c) in zip((2, 1, 0), bars):
        ax.barh(y, v, height=0.55, color=c)
        ax.text(v + 4, y, f"hidden size {v}", va="center", fontsize=24, color=INK)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([b[0] for b in bars])
    ax.set_xlim(0, 330)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    ink_labels(ax, size=22)
    note(fig, "Hidden sizes tried in steps of 32: 64 trains (7.4 GiB peak), 96 runs out of memory. "
              "At 0.25° not even 64 fits on one GPU.")
    save(fig, out, "02-problem.png")


def _mini_graph(ax, stage):
    """Small graph split over two GPUs; stage 1 split, 2 exchange, 3 compute."""
    a = {"a1": (1.0, 4.2), "a2": (2.2, 2.6), "a3": (1.0, 1.0), "a4": (3.6, 3.8), "a5": (3.6, 1.4)}
    b = {"b1": (6.4, 3.8), "b2": (6.4, 1.4), "b3": (7.8, 2.6), "b4": (8.9, 4.2)}
    pts = {**a, **b}
    local = [("a1", "a2"), ("a2", "a3"), ("a2", "a4"), ("a2", "a5"), ("a4", "a5"),
             ("b1", "b3"), ("b2", "b3"), ("b3", "b4"), ("b1", "b2")]
    cut = [("a4", "b1"), ("a5", "b2")]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    for x0, c in ((0.3, GPU_COLOURS[0]), (5.2, GPU_COLOURS[1])):
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x0, 0.3), 4.5, 4.6, boxstyle="round,pad=0.08", facecolor="#f4f4ef", edgecolor=c,
            linewidth=2))
    ax.text(2.55, 5.05, "GPU 1", ha="center", fontsize=17, weight="bold", color=GPU_COLOURS[0])
    ax.text(7.45, 5.05, "GPU 2", ha="center", fontsize=17, weight="bold", color=GPU_COLOURS[1])
    for u, v in local:
        ax.plot(*zip(pts[u], pts[v]), color=MUTED, alpha=0.5, linewidth=1.6, zorder=1)
    copies = {"a4": (5.6, 4.4), "a5": (5.6, 0.75), "b1": (4.4, 2.6)}
    if stage == 1:
        for u, v in cut:
            ax.plot(*zip(pts[u], pts[v]), color=WARN, linestyle="--", linewidth=2.2, zorder=1)
    if stage >= 2:
        for src, dst in (("a4", "b1"), ("a5", "b2"), ("b1", "a4")):
            h = copies[src]
            if stage == 2:
                ax.add_patch(matplotlib.patches.FancyArrowPatch(
                    pts[src], h, arrowstyle="-|>", mutation_scale=18, color=WARN,
                    linewidth=2, connectionstyle="arc3,rad=-0.3", zorder=2))
            ax.plot(*zip(h, pts[dst]), color=MUTED, alpha=0.8, linewidth=1.6, zorder=1)
            ax.scatter(*h, s=260, facecolors="white", linewidths=2.5, zorder=4,
                       edgecolors=GPU_COLOURS[0] if src.startswith("a") else GPU_COLOURS[1])
    for k, (x, y) in pts.items():
        c = GPU_COLOURS[0] if k.startswith("a") else GPU_COLOURS[1]
        busy = stage == 3
        ax.scatter(x, y, s=300, color=c, edgecolors=INK if busy else "white",
                   linewidths=2.5 if busy else 1.5, zorder=5)


def s04_framework(out):
    fig = slide("Each GPU owns part of the graph; neighbours from other GPUs arrive as copies",
                "What every layer does on every GPU")
    steps = [("1. Split", "each GPU owns some nodes;\ndashed: edges between GPUs"),
             ("2. Exchange", "each GPU sends copies of its\nborder nodes (the halo)"),
             ("3. Compute", "each GPU updates only its own\nnodes, from own nodes + copies")]
    for i, (head, text) in enumerate(steps):
        ax = fig.add_axes([0.02 + i * 0.33, 0.27, 0.3, 0.45])
        _mini_graph(ax, i + 1)
        fig.text(0.04 + i * 0.33, 0.22, head, fontsize=24, weight="bold", color=INK)
        fig.text(0.04 + i * 0.33, 0.19, text, fontsize=17, color=MUTED, va="top")
        if i < 2:
            fig.text(0.335 + i * 0.33, 0.5, "→", fontsize=40, color=MUTED, ha="center",
                     va="center")
    note(fig, "Steps 2–3 repeat for every layer; gradients are averaged once per step. "
              "The result matches one GPU to round-off (float64 errors < 2e-13).")
    save(fig, out, "04-framework.png")


def s05_first_split(out, graph):
    fig = slide("A natural first split: the same number of grid nodes per GPU",
                "Coordinate Bisection: halve the ocean grid along its longest axis, twice")
    own = owners(PAPER, "rcb", graph)[0]
    ax = fig.add_axes([0.15, 0.16, 0.7, 0.6])
    map_layer(ax, graph.layers[0], own, 2.4)
    counts = np.bincount(own, minlength=4)
    fig.text(0.5, 0.095, f"{counts.min():,}–{counts.max():,} grid nodes per GPU",
             ha="center", fontsize=24, color=INK)
    note(fig, "1° grid: 42,348 ocean grid nodes. Mesh nodes (44,238 on three levels) go to the "
              "GPU whose grid nodes they lie over.")
    save(fig, out, "05-first-split.png")


def s06_imbalance(out, graph, model):
    fig = slide("Equal grid nodes, unequal work: one GPU does 10% more",
                "Coordinate Bisection, paper's model: each GPU's share (100% = even), "
                "from the cost model and measured")
    own = owners(PAPER, "rcb", graph)
    _, total = per_gpu_work(graph, model, own, 4)
    cells = np.bincount(own[0], minlength=4)
    comp = []
    for g in range(4):
        p = json.load(open(glob.glob(os.path.join(
            R, "breakdown/bd-w256-4gpu/*", f"*-rcb-rep1.json.profile-rank{g}.json"))[0]))
        comp.append(p["matrix multiply"] + p["other kernels"])
    comp = np.array(comp)
    series = [("grid nodes", 100 * cells / cells.mean(), OTHER),
              ("work (cost model)", 100 * total / total.mean(), "#c9a184"),
              ("GPU compute time (measured)", 100 * comp / comp.mean(), WARN)]
    ax = fig.add_axes([0.07, 0.15, 0.88, 0.56])
    x = np.arange(4)
    for j, (label, vals, c) in enumerate(series):
        xs = x + (j - 1) * 0.27
        ax.bar(xs, vals, width=0.25, color=c, label=label)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=15, color=INK)
    ax.axhline(100, color=INK, linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=20)
    ink_labels(ax, "x")
    ax.set_ylim(0, 128)
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=17, loc="upper right", ncol=3)
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    note(fig, "98% of the work is in the mesh layers, and the mesh is not spread over the ocean "
              "like the grid nodes. The model's work and the measured compute agree.")
    save(fig, out, "06-imbalance.png")


def _layer_table(fig, rows_, y=0.2):
    """Table of per-layer values: rows_ = [(label, [7 values]), ...]."""
    cols = ["Grid → mesh", "Mesh 0", "Mesh 1", "Mesh 2", "Up", "Down", "Mesh → grid"]
    fig.add_artist(plt.Line2D([0.027, 0.973], [y + 0.06, y + 0.06], color=GRID,
                              transform=fig.transFigure))
    fig.text(0.027, y, "layer", fontsize=17, color=MUTED)
    for i, c in enumerate(cols):
        fig.text(0.36 + i * 0.09, y, c, fontsize=16, weight="bold", color=INK, ha="center")
    for r, (label, values) in enumerate(rows_):
        yy = y - 0.06 * (r + 1)
        fig.text(0.027, yy, label, fontsize=17, color=MUTED)
        for i, v in enumerate(values):
            fig.text(0.36 + i * 0.09, yy, v, fontsize=18, color=INK, ha="center")


LAYER_KEYS = ("g2m", "m2m 0", "m2m 1", "m2m 2", "up 0->1", "down 1->0", "m2g")


def s07_span(out, graph, model):
    fig = slide("Span: every layer waits for its slowest GPU")
    fig.text(0.027, 0.69, r"$work(\mathrm{gpu, layer}) = e \cdot \#\mathrm{edges} "
             r"+ v \cdot \#\mathrm{nodes}$", fontsize=28, color=INK)
    fig.text(0.027, 0.63, "#edges: edges of the layer that end at this GPU's nodes;  "
             "e, v: cost per edge and per node", fontsize=17, color=MUTED)
    fig.text(0.027, 0.47, r"$span = \sum_{\mathrm{layer}}\ passes \times "
             r"\max_{\mathrm{gpu}}\ work(\mathrm{gpu, layer})$", fontsize=28, color=INK)
    fig.text(0.027, 0.39, "weighted edge updates per step on the slowest path",
             fontsize=18, color=MUTED)
    own = owners(PAPER, "rcb", graph)
    per_set, _ = per_gpu_work(graph, model, own, 4)
    w = per_set["m2m 0"] / model.uses["m2m 0"] / 1e3
    ax = fig.add_axes([0.68, 0.37, 0.27, 0.36])
    hi = w.max()
    for g, v in enumerate(w):
        ax.bar(g, v, width=0.65, color=OURS if v == hi else OTHER)
        if v < hi:
            ax.add_patch(plt.Rectangle((g - 0.325, v), 0.65, hi - v, fill=False,
                                       linestyle="--", edgecolor=MUTED))
    ax.axhline(hi, color=OURS, linewidth=1.5)
    ax.text(3.45, hi, " max", va="center", fontsize=16, color=OURS, weight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=15)
    ax.set_yticks([])
    ax.set_ylim(0, hi * 1.08)
    ax.set_title("work in mesh level 0 (dashed: waiting)", fontsize=16, color=INK)
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    _layer_table(fig, [
        ("passes per step", [f"{int(model.uses[k])}" for k in LAYER_KEYS]),
        ("cost per edge  e", [f"{model.work_weights(k)[0]:.2f}" for k in LAYER_KEYS]),
        ("cost per node  v", [f"{model.work_weights(k)[1]:.2f}" for k in LAYER_KEYS]),
    ], y=0.26)
    note(fig, "e, v: multiply-adds of the layer's networks relative to one mesh edge. Grid–mesh "
              "layers are narrow (32-feature edges), so their edges are cheap.")
    save(fig, out, "07-span.png")


def s08_halo(out, model):
    fig = slide("Halo traffic: node copies the busiest GPU receives")
    fig.text(0.027, 0.69, r"$halo(\mathrm{gpu, layer}) = \#\mathrm{remote\ senders}$",
             fontsize=28, color=INK)
    fig.text(0.027, 0.63, "nodes on other GPUs with an edge of the layer into this GPU, "
             "each counted once", fontsize=17, color=MUTED)
    fig.text(0.027, 0.47, r"$traffic = \max_{\mathrm{gpu}} \sum_{\mathrm{layer}}\ exchanges"
             r" \times halo(\mathrm{gpu, layer})$", fontsize=28, color=INK)
    fig.text(0.027, 0.39, "node copies per step", fontsize=18, color=MUTED)
    ax = fig.add_axes([0.7, 0.33, 0.26, 0.42])
    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 10)
    ax.axis("off")
    for x0, name in ((0.2, "GPU A"), (5.6, "GPU B")):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x0, 0.5), 4.2, 8.2,
                     boxstyle="round,pad=0.1", facecolor="#f2f3ec", edgecolor="none"))
        ax.text(x0 + 2.1, 9.3, name, ha="center", fontsize=18, weight="bold", color=INK)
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
    ax.text(7.8, -0.6, "halo(B) = 2", fontsize=19, color=OURS, ha="center", style="italic")
    _layer_table(fig, [("exchanges per step", [f"{int(model.exchanges[k])}" for k in LAYER_KEYS])],
                 y=0.2)
    note(fig, "Exchanges: how often a training step needs fresh copies of a layer's senders.")
    save(fig, out, "08-halo.png")


def s09_combination(out):
    sm = summary_10330()
    f, st = sm["fit"], sm["strategies"]
    fig = slide("Span dominates the step time",
                f"Fitted on 18 measured partitions: paper's model, 1° paper-sized cluster mesh, "
                f"4 GPUs (R² = {f['r2']:.2f})")
    fig.text(0.027, 0.66, rf"$time \approx {f['constant_ms']:.0f}\ \mathrm{{ms}} + "
             rf"{f['span_us']:.2f}\ \mu s \times span + {f['traffic_us']:.2f}\ \mu s "
             rf"\times traffic$", fontsize=30, color=INK)
    ax = fig.add_axes([0.25, 0.14, 0.68, 0.42])
    parts = []
    for k in ("rcb", "model_bands"):
        v = st[k]
        parts.append((NAMES[k], f["constant_ms"], f["span_us"] * v["span"] / 1e3,
                      f["traffic_us"] * v["traffic"] / 1e3))
    for y, (name, c, sp, tr) in zip((1, 0), parts):
        ax.barh(y, c, height=0.5, color="#d8d8d0")
        ax.barh(y, sp, left=c, height=0.5, color=OURS if y == 0 else OTHER)
        ax.barh(y, tr, left=c + sp, height=0.5, color=WARN)
        ax.text(c / 2, y, "fixed", ha="center", va="center", fontsize=17, color=INK)
        ax.text(c + sp / 2, y, f"span {sp:.0f} ms", ha="center", va="center",
                fontsize=20, color="white", weight="bold")
        ax.text(c + sp + tr + 8, y, f"traffic {tr:.1f} ms  →  {c + sp + tr:.0f} ms",
                va="center", fontsize=19, color=INK)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([p[0] for p in parts])
    ink_labels(ax, size=21)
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
                "Fit on 7 deliberately skewed or scrambled partitions; predict 11 real strategies")
    ax = fig.add_axes([0.3, 0.12, 0.42, 0.62])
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
                    fontsize=18, color=OURS if k == "model_bands" else INK,
                    ha="left" if dx > 0 else "right",
                    weight="bold" if k == "model_bands" else "normal")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted (ms per step)", fontsize=18, color=MUTED)
    ax.set_ylabel("Measured (ms per step)", fontsize=18, color=MUTED)
    ax.legend(frameon=False, fontsize=16, loc="upper left")
    clean(ax, grid="both")
    ax.spines["left"].set_visible(True)
    rel = err / t[~syn]
    fig.text(0.76, 0.5, f"{100 * np.sqrt((rel ** 2).mean()):.1f} %", fontsize=60,
             weight="bold", color=OURS)
    fig.text(0.76, 0.44, "average prediction error\nfor the 11 real strategies",
             fontsize=20, color=INK, va="top")
    fig.text(0.76, 0.31, f"{np.sqrt((err ** 2).mean()):.1f} ms per step on average\n"
             f"largest: {abs(err).max():.0f} ms ({100 * abs(rel).max():.1f} %)",
             fontsize=18, color=MUTED, va="top", linespacing=1.5)
    note(fig, "Paper's model, 1° paper-sized cluster mesh, 4 GPUs. Fitting on all 18 gives R² 0.98.")
    save(fig, out, "10-prediction.png")


def s11_waves(out, graph):
    sm = summary_10330()
    f, st = sm["fit"], sm["strategies"]

    def pred(k):
        return f["constant_ms"] + f["span_us"] * st[k]["span"] / 1e3 + f["traffic_us"] * st[k]["traffic"] / 1e3

    floor = f["constant_ms"] + f["span_us"] * st["rcb"]["span_ideal"] / 1e3 + f["traffic_us"] * min(
        v["traffic"] for v in st.values()) / 1e3
    fig = slide(f"{WAVES} gets within {pred('model_bands') - floor:.0f} ms of the best "
                "possible partition",
                "Predicted time per training step after each stage; paper's model, 1°, 4 GPUs")
    stages = [("rcb", "Coordinate Bisection", "equal grid nodes"),
              ("lon_bands_cost", "1. Equal-Load Slices", "equal measured work"),
              ("model_bands", f"2. {WAVES}", "each layer's borders tuned by the model")]
    ax = fig.add_axes([0.3, 0.16, 0.6, 0.54])
    for y, (k, name, how) in zip((2, 1, 0), stages):
        ours = k == "model_bands"
        t = pred(k)
        ax.barh(y, t, height=0.55, color=OURS if ours else OTHER)
        ax.text(t + 12, y, f"{t:.0f} ms", va="center", fontsize=26, color=INK,
                weight="bold" if ours else "normal")
        ax.text(-20, y + 0.08, name, ha="right", va="bottom", fontsize=24,
                color=OURS if ours else INK, weight="bold")
        ax.text(-20, y - 0.04, how, ha="right", va="top", fontsize=18, color=MUTED)
    ax.plot([floor, floor], [-0.45, 2.45], color=INK, linestyle="--", linewidth=3)
    ax.text(floor, 2.55, f"best possible: {floor:.0f} ms", ha="center", va="bottom",
            fontsize=26, color=INK, weight="bold")
    ax.set_xlim(0, 900)
    ax.set_ylim(-0.5, 2.9)
    ax.axis("off")
    note(fig, "Best possible: every GPU gets exactly a quarter of every layer's work. "
              f"{WAVES} takes about 5 s to compute.")
    save(fig, out, "11-waves.png")


def s12_layers(out, graph, model):
    fig = slide(f"{WAVES} balances every layer; Coordinate Bisection only the grid",
                "Nodes coloured by owning GPU; below each map: the busiest GPU's extra work "
                "in that layer")
    cols = [(0, "Ocean grid", 0.6), (1, "Mesh level 0", 2.5), (2, "Mesh level 1", 7)]
    x0, w = 0.09, 0.295
    for c, (_, title, _) in enumerate(cols):
        fig.text(x0 + c * w + w / 2, 0.73, title, fontsize=22, weight="bold", color=INK,
                 ha="center")
        if c:
            fig.add_artist(plt.Line2D([x0 + c * w, x0 + c * w], [0.08, 0.75], color=GRID,
                                      linewidth=2, transform=fig.transFigure))
    fig.add_artist(plt.Line2D([0.02, 0.98], [0.4, 0.4], color=GRID, linewidth=2,
                              transform=fig.transFigure))
    for r, k in enumerate(("rcb", "model_bands")):
        own = owners(PAPER, k, graph)
        fig.text(0.035, 0.57 - r * 0.33, NAMES[k], fontsize=21, weight="bold",
                 color=OURS if k == "model_bands" else INK, rotation=90, va="center",
                 ha="center")
        for c, (li, _, size) in enumerate(cols):
            ax = fig.add_axes([x0 + c * w + 0.01, 0.46 - r * 0.33, w - 0.02, 0.25])
            map_layer(ax, graph.layers[li], own[li], size, labels=False)
            imb = layer_imbalance(graph, model, own, li)
            fig.text(x0 + c * w + w / 2, 0.425 - r * 0.33,
                     f"busiest GPU: {100 * imb:+.1f}% work", ha="center", fontsize=18,
                     color=WARN if imb > 0.05 else OURS, weight="bold")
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
    ax = fig.add_axes([0.08, 0.2, 0.86, 0.52])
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
            ax.text(xi, a + b + 10, f"{b:.0f}", ha="center", fontsize=15, color=INK)
        fig.text(0.08 + 0.86 * (x.mean() + 0.6) / 9.2, 0.085, NAMES[k], ha="center",
                 fontsize=22, color=OURS if k == "model_bands" else INK, weight="bold")
    ax.set_xlim(-0.6, 8.6)
    ax.set_xticks(list(range(4)) + list(range(5, 9)))
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)] * 2, fontsize=16)
    ax.set_ylabel("ms of GPU time per step", fontsize=16, color=MUTED)
    ax.legend(frameon=False, fontsize=18, loc="upper right")
    clean(ax, grid="y")
    note(fig, "Paper's model, 1°, 4 GPUs; GPU kernel time over 5 profiled steps (communication "
              "kernels partly overlap computing). The busiest GPU (GPU 1) waits least.")
    save(fig, out, "14-waiting.png")


def s15_strategies(out, rs):
    fig = slide(f"{WAVES} is at least as fast as every other strategy",
                "Paper's model, 1°, 4 GPUs, time per training step")
    keys = ["model_refined", "model_bands", "per_layer_geo_rcb", "mesh0_metis_unweighted",
            "per_layer_rcb", "rcb"]
    vals = [row(rs, "scaling-1deg", "w256-4gpu", k)["median"] for k in keys]
    order = np.argsort(vals)
    ax = fig.add_axes([0.3, 0.12, 0.62, 0.62])
    for y, i in enumerate(order[::-1]):
        k = keys[i]
        ax.barh(y, vals[i], height=0.6, color=OURS if k.startswith("model_") else OTHER)
        ax.text(vals[i] + 5, y, f"{vals[i]:.0f} ms", va="center", fontsize=19, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([NAMES[keys[i]] for i in order[::-1]])
    ax.set_xlim(0, 880)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    ink_labels(ax, size=20)
    note(fig, "The top four differ by less than the run-to-run variation (up to 5%). Not shown: "
              "PhysicsNeMo's default split (Index Chunks, by node number), 18% slower.")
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


def one_gpu_runs():
    """Per-run medians (ms) and peaks (GiB) at hidden size 64 on one GPU.

    first: the first model built in a sweep process; later: every model
    rebuilt after it in the same process; original: the unpartitioned model,
    one fresh process per run.
    """
    def runs(*patterns):
        files = [f for pat in patterns for f in glob.glob(os.path.join(R, pat))]
        return [json.load(open(f)) for f in sorted(files)]

    first = runs("scaling-1gpu/w64-1gpu/*/w64-1gpu-rcb-rep1.json",
                 "diag-1gpu/w64-1gpu/*/w64-1gpu-lon_bands-rep1.json")
    later = runs("scaling-1gpu/w64-1gpu/*/w64-1gpu-rcb-rep[23].json",
                 "diag-1gpu/w64-1gpu/*/w64-1gpu-rcb-rep?.json",
                 "diag-1gpu/w64-1gpu/*/w64-1gpu-lon_bands-rep[23].json")
    original = runs("scaling-1gpu/w64-original/*/*-rep1.json",
                    "diag-1gpu/w64-original-?/*/*-rep1.json")
    return {k: ([d["median_ms"] for d in v], [max(d["peak_gib_per_rank"]) for d in v])
            for k, v in (("first", first), ("later", later), ("original", original))}


def s17_one_gpu(out):
    runs = one_gpu_runs()
    fig = slide("On one GPU, our parallel code adds no overhead",
                "Paper's model at hidden size 64 (the largest that fits), 1°, one GPU")
    bars = [("original", "Original\nmodel", OTHER),
            ("first", "Our code,\nfirst model", OURS),
            ("later", "Our code,\nlater models", OURS)]
    ax = fig.add_axes([0.07, 0.17, 0.5, 0.5])
    for x, (k, name, col) in enumerate(bars):
        t = runs[k][0]
        ax.bar(x, np.median(t), width=0.6, color=col)
        lo, hi = min(t), max(t)
        label = f"{lo:.0f} ms" if hi - lo < 1 else f"{lo:.0f}–{hi:.0f} ms"
        ax.text(x, np.median(t) + 18, label, ha="center", fontsize=21, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{b[1]}\n({len(runs[b[0]][0])} runs)" for b in bars], fontsize=18)
    ink_labels(ax, "x")
    ax.set_ylim(0, 1000)
    ax.set_yticks([])
    ax.set_title("Time per training step", fontsize=20, color=MUTED, loc="left")
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax2 = fig.add_axes([0.66, 0.17, 0.3, 0.5])
    for x, (k, name, col) in enumerate((bars[0], ("later", "Our code", OURS))):
        m = max(runs[k][1])
        ax2.bar(x, m, width=0.6, color=col)
        ax2.text(x, m + 0.15, f"{m:.2f} GiB", ha="center", fontsize=21, color=INK)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Original\nmodel", "Our\ncode"], fontsize=18)
    ink_labels(ax2, "x")
    ax2.set_ylim(0, 9.2)
    ax2.set_yticks([])
    ax2.set_title("Peak memory", fontsize=20, color=MUTED, loc="left")
    clean(ax2, grid=None)
    ax2.spines["left"].set_visible(False)
    note(fig, "The first model built in a process runs ~15% faster than every later one: same "
              "results, steady GPU clocks, cause still open.")
    banner(fig, "WORK IN PROGRESS: being re-measured")
    save(fig, out, "17-one-gpu.png")


def s17_scaling(out, rs):
    # Perfect scaling is drawn from the fastest one-GPU time (the first model
    # of a process, slide 17): the conservative reference.
    t1 = min(one_gpu_runs()["first"][0])
    pts = [(g, row(rs, "scaling-1deg", f"w64-{g}gpu", "model_bands")["median"])
           for g in (2, 3, 4)]
    fig = slide(f"4 GPUs make a training step {t1 / pts[-1][1]:.1f}× shorter, "
                "communication included",
                "Hidden size 64 (the largest that fits on one GPU), measured time per training step")
    ax = fig.add_axes([0.1, 0.15, 0.82, 0.56])
    ax.bar(1, t1, width=0.6, color=OTHER)
    ax.text(1, t1 + 18, f"{t1:.0f} ms", ha="center", fontsize=20, color=INK)
    for g, t in pts:
        ax.bar(g, t, width=0.6, color=OURS)
        ax.plot([g - 0.34, g + 0.34], [t1 / g, t1 / g], color=INK, linestyle="--",
                linewidth=2.2, zorder=3)
        ax.text(g, max(t, t1 / g) + 18, f"{t:.0f} ms  ·  {t1 / t:.1f}× faster", ha="center",
                fontsize=20, color=INK)
    ax.plot([], [], color=INK, linestyle="--", label="perfect scaling (one GPU's time / N)")
    ax.legend(frameon=False, fontsize=18, loc="upper right")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1 GPU", "2 GPUs", "3 GPUs", "4 GPUs"], fontsize=21)
    ink_labels(ax, "x")
    ax.set_ylabel("ms per training step", fontsize=18, color=MUTED)
    ax.set_ylim(0, t1 * 1.25)
    clean(ax, grid="y")
    note(fig, "Our code throughout; 1 GPU: the fastest measured run. "
              "Communication grows with the GPU count.")
    save(fig, out, "18-scaling.png")


def s18_rollout(out, rs):
    fig = slide("Split over 4 GPUs, the paper's 7-step training fits at 0.25°",
                "Training on 7-step forecasts keeps multi-day forecasts accurate; "
                "peak memory per GPU at 0.25° (675k grid points)")
    cap = 11.0  # GTX 1080 Ti
    pts = [("4 GPUs, 1 step", row(rs, "scaling-025", "q128-4gpu", "model_refined")),
           ("4 GPUs, 4 steps", row(rs, "settings-extra", "q128-ar4", "model_refined")),
           ("4 GPUs, 7 steps", row(rs, "settings-extra", "q128-ar7", "model_refined"))]
    ax = fig.add_axes([0.24, 0.13, 0.66, 0.58])
    ax.barh(3, cap, height=0.55, color="white", edgecolor=WARN, hatch="//", linewidth=2)
    ax.text(cap + 0.25, 3, "out of memory", va="center", fontsize=24, color=WARN,
            weight="bold")
    ax.text(-0.3, 3, "1 GPU, 1 step", ha="right", va="center", fontsize=24, color=INK,
            weight="bold")
    for y, (name, r) in zip((2, 1, 0), pts):
        last = y == 0
        ax.barh(y, r["peak"], height=0.55, color=OURS if last else OTHER)
        ax.text(r["peak"] + 0.25, y, f"{r['peak']:.1f} GiB", va="center", fontsize=24,
                color=INK, weight="bold" if last else "normal")
        ax.text(-0.3, y + 0.06, name, ha="right", va="bottom", fontsize=24,
                color=OURS if last else INK, weight="bold")
        ax.text(-0.3, y - 0.04, f"{r['median'] / 1e3:.1f} s per training step", ha="right", va="top", fontsize=17,
                color=MUTED)
    ax.plot([cap, cap], [-0.45, 3.45], color=INK, linestyle="--", linewidth=2.5)
    ax.text(cap, 3.55, f"GPU memory: {cap:.0f} GiB", ha="center", va="bottom", fontsize=22,
            color=INK, weight="bold")
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 4.0)
    ax.axis("off")
    note(fig, "1 GPU: the original model runs out of memory at hidden sizes 64, 96 and 128. 4 GPUs: "
              "paper's layers at hidden size 128, WAVES + SURF, gradient checkpointing.")
    save(fig, out, "19-rollout.png")


def banner(fig, text):
    fig.text(0.5, 0.5, text,
             ha="center", va="center", fontsize=34, weight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#b3261e", alpha=0.92,
                       edgecolor="none"))


def s19_transformer(out, rs):
    in_ = row(rs, "scaling-1deg", "w256-4gpu", "model_bands")
    gt = row(rs, "transformer", "w256-4gpu", "model_bands")
    fig = slide(f"The Graph Transformer trains {in_['median'] / gt['median']:.1f}× faster "
                "with half the memory",
                "A small neural network per edge vs. projections per node and dot products per edge")
    for i, metric in enumerate(("median", "peak")):
        ax = fig.add_axes([0.08 + i * 0.47, 0.15, 0.38, 0.52])
        v = [in_[metric], gt[metric]]
        ax.bar([0, 1], v, width=0.55, color=[OTHER, OURS])
        for x, y in enumerate(v):
            ax.text(x, y * 1.03, f"{y:.0f} ms" if metric == "median" else f"{y:.1f} GiB",
                    ha="center", fontsize=23, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Interaction\nNetwork", "Graph\nTransformer"], fontsize=18)
        ink_labels(ax, "x")
        ax.set_yticks([])
        ax.set_ylim(0, max(v) * 1.2)
        ax.set_title("Time per training step" if i == 0 else "Peak memory per GPU",
                     fontsize=21, color=MUTED, loc="left")
        clean(ax, grid=None)
        ax.spines["left"].set_visible(False)
    note(fig, "Paper's hidden sizes, 1°, 4 GPUs, WAVES. About 6× fewer multiply-adds in the mesh "
              "layers. Speed only: forecast accuracy not yet compared.")
    banner(fig, "TODO: the Graph Transformer's forecast accuracy is untested")
    save(fig, out, "21-transformer.png")


def s20_transformer_partition(out, rs):
    fig = slide("For the Graph Transformer, the partition barely matters",
                f"How much faster {WAVES} is than Coordinate Bisection (paper's hidden sizes, "
                "4 GPUs)")
    bars = []
    for study, name in (("scaling-1deg", "Interaction Network"), ("transformer", "Graph Transformer")):
        a = row(rs, study, "w256-4gpu", "rcb")["median"]
        b = row(rs, study, "w256-4gpu", "model_bands")["median"]
        bars.append((name, a / b - 1, a, b))
    ax = fig.add_axes([0.14, 0.18, 0.76, 0.52])
    for x, (name, g, a, b) in enumerate(bars):
        ax.bar(x, 100 * g, width=0.5, color=OURS if x == 0 else OTHER)
        ax.text(x, 100 * g + 0.3, f"{100 * g:.0f}% faster", ha="center", fontsize=25, color=INK)
        ax.text(x, -1.4, f"{a:.0f} → {b:.0f} ms", ha="center", fontsize=18, color=MUTED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([b[0] for b in bars], fontsize=21)
    ink_labels(ax, "x")
    ax.tick_params(axis="x", pad=36)
    ax.set_ylabel(f"speed-up of {WAVES} (%)", fontsize=18, color=MUTED)
    ax.set_ylim(0, 14)
    clean(ax, grid="y")
    note(fig, "The step-time model counts work per edge; the transformer's work is per node, "
              "so balancing edges buys less.")
    banner(fig, "TODO: the Graph Transformer's forecast accuracy is untested")
    save(fig, out, "22-transformer-partition.png")


def s01_title(out):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    if os.path.exists(STYLE + "/title-background.png"):  # slide template, not in git
        ax.imshow(plt.imread(STYLE + "/title-background.png"), aspect="auto",
                  interpolation="none")
    ax.axis("off")
    fig.text(0.0135, 0.882, "DPHPC project · Njord GraphEFM", fontsize=23, weight="bold",
             color="black", family="Calibri")
    fig.text(0.0135, 0.80, "Scaling ML Ocean Forecasting with Multi-GPU Parallelism", fontsize=38,
             weight="bold", color="black", family="Calibri")
    save(fig, out, "01-title.png")


def s03_setup(out):
    fig = slide("Setup: the paper's model on four student GPUs")
    cards = [
        ("Hardware", "4×", "GTX 1080 Ti, 11 GB each", ["one node, fp32", "PyTorch + PhysicsNeMo"]),
        ("Model", "6", "processor layers (Njord)", ["hidden size 256", "grid / mesh-node features 128",
                                                    "grid–mesh edge features 32"]),
        ("Graph", "3", "mesh levels (K-means clusters)", ["33.8k / 8.4k / 2.1k mesh nodes",
                                                         "grid: 42k nodes at 1°,", "675k at 0.25°"]),
        ("Measurement", "57+", "timed steps per strategy", ["3 runs of 19–26 steps,",
                                                                "interleaved, shuffled order",
                                                                "median step time, peak memory"]),
    ]
    for i, (head, big, unit, lines) in enumerate(cards):
        x = 0.03 + i * 0.24
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (x, 0.12), 0.22, 0.6, boxstyle="round,pad=0.005,rounding_size=0.015",
            transform=fig.transFigure, facecolor="#f2f3ec", edgecolor="none"))
        fig.text(x + 0.015, 0.66, head, fontsize=24, weight="bold", color=OURS)
        fig.text(x + 0.015, 0.5, big, fontsize=64, weight="bold", color=INK)
        fig.text(x + 0.015, 0.44, unit, fontsize=18, color=INK)
        for j, line in enumerate(lines):
            fig.text(x + 0.015, 0.36 - j * 0.055, line, fontsize=17, color=MUTED)
    note(fig, "Smaller models in the scaling runs shrink hidden size and the other widths together.")
    save(fig, out, "03-setup.png")


def s05_backends(out, rs):
    fig = slide("Two ways to exchange the halo: PhysicsNeMo matches or beats point-to-point",
                "PhysicsNeMo: NVIDIA's distributed-graph library. Point-to-point: our own "
                "send/receive between GPUs")
    cases = [("Paper's model, 4 GPUs", ("scaling-1deg", "w256-4gpu"), ("settings-1deg", "p2p")),
             ("Hidden size 128, 2 GPUs", ("scaling-1deg", "w128-2gpu"),
              ("settings-1deg", "w128-2gpu-p2p"))]
    ax = fig.add_axes([0.1, 0.15, 0.82, 0.56])
    for i, (label, pn, p2p) in enumerate(cases):
        a = row(rs, *pn, "model_bands")["median"]
        b = row(rs, *p2p, "model_bands")["median"]
        x = i * 3
        ax.bar(x, a, width=0.9, color=OURS, label="PhysicsNeMo" if i == 0 else None)
        ax.bar(x + 1, b, width=0.9, color=OTHER, label="point-to-point" if i == 0 else None)
        for xx, v in ((x, a), (x + 1, b)):
            ax.text(xx, v + 10, f"{v:.0f} ms", ha="center", fontsize=20, color=INK)
        ax.text(x + 0.5, -75, label, ha="center", fontsize=20, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(0, 850)
    ax.legend(frameon=False, fontsize=19, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    note(fig, f"Time per training step with {WAVES}, median of 3 interleaved runs. "
              "Correctness: both backends match one GPU to round-off.")
    save(fig, out, "20-backends.png")


def draw_stack(ax, graph, own, layers=(0, 1, 2), sizes=(0.25, 1.2, 4.0),
               names=("grid", "mesh 0", "mesh 1")):
    """Layers as tilted planes stacked on top of each other, nodes coloured by GPU."""
    for level, (li, size, name) in enumerate(zip(layers, sizes, names)):
        ll = graph.layers[li].lon_lat
        u = (ll[:, 0] + 180) / 360
        v = (ll[:, 1] + 80) / 170
        off = level * 0.56

        def tf(uu, vv):
            return uu + 0.45 * vv, 0.46 * vv + off

        corners = np.array([tf(0, 0), tf(1, 0), tf(1, 1), tf(0, 1)])
        ax.add_patch(plt.Polygon(corners, closed=True, facecolor="white", edgecolor=MUTED,
                                 linewidth=1.2, alpha=0.92, zorder=2 * level))
        x, y = tf(u, v)
        for g in range(4):
            m = own[li] == g
            ax.scatter(x[m], y[m], s=size, color=GPU_COLOURS[g], linewidths=0,
                       rasterized=True, zorder=2 * level + 1)
        ax.text(-0.04, off + 0.05, name, ha="right", fontsize=14, color=MUTED)
    ax.set_xlim(-0.28, 1.5)
    ax.set_ylim(-0.05, 0.56 * (len(layers) - 1) + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def s21_takeaways(out, rs):
    fig = slide("Takeaways")
    rcb = row(rs, "scaling-1deg", "w256-4gpu", "rcb")["median"]
    wav = row(rs, "scaling-1deg", "w256-4gpu", "model_bands")["median"]
    gt = row(rs, "transformer", "w256-4gpu", "model_bands")["median"]
    cards = [
        (f"{100 * (rcb / wav - 1):.0f}%", "faster training\nwith WAVES",
         "partition chosen by a\nstep-time model; memory\nbalanced to within 0.4%"),
        ("5×", "larger hidden size\non four GPUs",
         "than on one; the speed-up\nis capped by communication"),
        ("7", "rollout steps\nfit at 0.25°",
         "the paper's training setup\nruns on four 11 GB GPUs\n(at half the hidden size)"),
        (f"{wav / gt:.1f}×", "faster training:\nGraph Transformer",
         "with half the memory; for\nit the partition barely\nmatters"),
    ]
    pending = {3}  # Graph Transformer: forecast accuracy untested
    for i, (big, head, text) in enumerate(cards):
        x = 0.027 + i * 0.239
        grey = i in pending
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (x, 0.12), 0.225, 0.62, boxstyle="round,pad=0.005,rounding_size=0.015",
            transform=fig.transFigure, facecolor="#f7f7f4" if grey else "#f2f3ec",
            edgecolor="none"))
        fig.text(x + 0.015, 0.52, big, fontsize=80, weight="bold",
                 color="#c8c8c0" if grey else OURS)
        fig.text(x + 0.015, 0.47, head, fontsize=22, weight="bold",
                 color="#b4b4ac" if grey else INK, va="top")
        fig.text(x + 0.015, 0.33, text, fontsize=17, color="#c0c0b8" if grey else MUTED,
                 va="top")
        if grey:
            fig.text(x + 0.015, 0.68, "PENDING: accuracy untested", fontsize=17,
                     weight="bold", color="#b3261e", va="top")
    save(fig, out, "23-takeaways.png")


def main():
    global DECK
    from matplotlib.backends.backend_pdf import PdfPages
    out = sys.argv[1]
    deck = sys.argv[2] if len(sys.argv) > 2 else "docs/benchmarks-presentation.pdf"
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42})  # embed TrueType fonts in the deck
    with PdfPages(deck) as DECK:
        slides(out)
    DECK = None
    assert SAVED == sorted(SAVED), f"slides out of order: {SAVED}"
    print(f"{len(SAVED)} slides in {out}; deck: {deck}")


def slides(out):
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.graph import load_viewer_graph
    graph = load_viewer_graph(*GRAPH)
    model = CostModel.load(COST)
    rs = rows()
    s01_title(out)
    s02_problem(out, rs)
    s03_setup(out)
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
    s17_one_gpu(out)
    s17_scaling(out, rs)
    s18_rollout(out, rs)
    s05_backends(out, rs)
    s19_transformer(out, rs)
    s20_transformer_partition(out, rs)
    s21_takeaways(out, rs)


if __name__ == "__main__":
    main()
