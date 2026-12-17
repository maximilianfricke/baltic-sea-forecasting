"""Full-slide figures for the presentation: one point per slide.

    python -m benchmarks.presentation OUT_DIR [DECK_PDF]

Reads existing results (benchmark_results/...) and the 1° graph in
sample_data/. Every slide is a 16:9 PNG (3840x2160) in OUT_DIR whose title
states its point, plus the same slide as SVG; all slides also go, in order, into one PDF deck
(default docs/scaling-ml-ocean-forecasting.pdf).
"""

# Standard library
import csv
import glob
import json
import os
import re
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
    import textwrap
    fig.text(0.027, 0.022, "\n".join(textwrap.wrap(text, 160, break_on_hyphens=False)), fontsize=15, color=MUTED,
             va="bottom", linespacing=1.35)


BAR_EDGE = dict(edgecolor=INK, linewidth=0.8)
ERR = dict(fmt="none", ecolor=INK, elinewidth=2.2, capsize=14, capthick=2.2, zorder=4)


def clean(ax, grid="y", xlabel=None, ylabel=None, title=None):
    """Standard axes: left and bottom axes drawn with outward ticks, a light grid
    on the value axis, axis labels as 'Measure [unit]', an optional title."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(colors=INK, labelsize=15, direction="out", length=5, width=1.2)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=18, color=INK, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=18, color=INK, labelpad=10)
    if title:
        ax.set_title(title, fontsize=20, color=INK, pad=12)


def ink_labels(ax, axis="y", size=None):
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for label in labels:
        label.set_color(INK)
        if size:
            label.set_fontsize(size)


DECK_PATH = "docs/scaling-ml-ocean-forecasting.pdf"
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


# --- statistics (Hoefler & Belli, SC'15) -------------------------------------
# The independent unit is a run (a round of the interleaved sweep, or one fresh
# launch), not a step: steps within a run share the process and the node's
# state. Each run contributes the median of its timed steps (GPUs synchronised
# before and after every step). Per configuration we report the arithmetic mean
# of the runs (times are costs, rule 3) with a 95% t-interval, after checking
# the runs for normality (Shapiro-Wilk, rule 6). Ratios are ratios of mean
# times (rule 4) with a 95% bootstrap interval, resampling rounds jointly when
# the runs were interleaved (paired) and independently otherwise.

TIME_LABEL = "Time per training step [ms]"


def runs_in(pattern, by="round"):
    """{run: median timed step (ms)} of the result files matching a glob under
    benchmark_results/. by="round": keyed by (job, round) of an interleaved
    sweep, so rounds of several jobs pool and pair within their own round;
    by="launch": keyed by the case name, one fresh launch per case."""
    out = {}
    for f in sorted(glob.glob(os.path.join(R, pattern))):
        m = re.search(r"-rep(\d+)\.json$", f)
        if not m:
            continue
        d = json.load(open(f))
        parts = f.replace(os.sep, "/").split("/")
        # rounds of several jobs pool: (job, round) keeps pairs within a round
        key = (parts[-2], int(m.group(1))) if by == "round" else parts[-3]
        out[key] = float(np.median(d["step_ms"][d["warmup_steps"]:]))
    assert out, f"no runs match {pattern}"
    return out


def run_medians(study, case, strategy):
    """{round: median timed step (ms)} of one case and strategy."""
    return runs_in(os.path.join(study, case, "*", f"{case}-{strategy}-rep*.json"))


NORMALITY = []  # (label, Shapiro-Wilk p) of every summarised configuration


def mean_ci(runs, label=""):
    """Mean over runs and the half-width of its 95% t-interval."""
    from scipy import stats
    x = np.asarray(list(runs.values() if isinstance(runs, dict) else runs), float)
    if len(x) >= 3 and np.ptp(x) > 0:
        NORMALITY.append((label, stats.shapiro(x).pvalue))
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def ratio_ci(slow, fast, paired=True, n=20000):
    """mean(slow) / mean(fast) with a 95% percentile-bootstrap interval."""
    rng = np.random.default_rng(0)
    if paired:
        keys = sorted(set(slow) & set(fast))
        a, b = np.array([slow[k] for k in keys]), np.array([fast[k] for k in keys])
        idx = rng.integers(0, len(keys), (n, len(keys)))
        boot = a[idx].mean(1) / b[idx].mean(1)
    else:
        a, b = np.array(list(slow.values())), np.array(list(fast.values()))
        boot = (a[rng.integers(0, len(a), (n, len(a)))].mean(1)
                / b[rng.integers(0, len(b), (n, len(b)))].mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return a.mean() / b.mean(), lo, hi


def speedup(ratio):
    """'1.11× (95% CI 1.09–1.13×)' from a ratio_ci() triple."""
    r, lo, hi = ratio
    return f"{r:.3f}× (95% CI {lo:.3f}–{hi:.3f}×)"


def measured_bar(ax, x, runs, color, width=0.6, horizontal=False, label=None):
    """Bar at the mean of the runs with its 95% CI as an error bar; returns
    (mean, half-width, end of the error bar) for placing labels."""
    m, h = mean_ci(runs, label or str(x))
    if horizontal:
        ax.barh(x, m, height=width, color=color, zorder=2, **BAR_EDGE)
        ax.errorbar(m, x, xerr=h, **ERR)
    else:
        ax.bar(x, m, width=width, color=color, zorder=2, **BAR_EDGE)
        ax.errorbar(x, m, yerr=h, **ERR)
    return m, h, m + h


def methods(n, how="interleaved rounds in one job", steps="8 timed steps after 3 warm-up"):
    """Standard one-line statistics note."""
    return (f"n = {n} runs per bar ({how}); run = median of {steps}, GPUs synchronised. "
            "Bar: mean; error bar: 95% CI (t).")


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
    fig = slide("One GPU fits only a quarter of the paper's hidden size",
                "Hidden size: features per mesh node (paper: 256). Paper's 6-layer model "
                "on its mesh, 1° data, 11 GB GPU")
    ax = fig.add_axes([0.33, 0.19, 0.6, 0.52])
    bars = [("1 GPU: largest that trains", 64, OURS),
            ("1 GPU: out of memory", 96, WARN), ("Paper's model", 256, OTHER)]
    for y, (label, v, c) in zip((2, 1, 0), bars):
        ax.barh(y, v, height=0.55, color=c, **BAR_EDGE)
        ax.text(v + 4, y, f"{v}", va="center", fontsize=22, color=INK)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([b[0] for b in bars], fontsize=20)
    ax.set_xlim(0, 300)
    clean(ax, grid="x", xlabel="Hidden size [features per mesh node]", ylabel="Configuration")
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
    comp, _ = profile_runs("rcb")
    share, share_h = ci_columns(100 * comp / comp.mean(1, keepdims=True))
    series = [("grid nodes", 100 * cells / cells.mean(), OTHER, None),
              ("work (cost model)", 100 * total / total.mean(), "#c9a184", None),
              ("GPU compute time (measured)", share, WARN, share_h)]
    ax = fig.add_axes([0.1, 0.17, 0.86, 0.53])
    x = np.arange(4)
    for j, (label, vals, c, h) in enumerate(series):
        xs = x + (j - 1) * 0.27
        ax.bar(xs, vals, width=0.25, color=c, label=label, **BAR_EDGE)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 2.5, f"{v:.0f}", ha="center", fontsize=14, color=INK)
    ax.axhline(100, color=INK, linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=18)
    ax.set_ylim(0, 130)
    ax.legend(frameon=False, fontsize=17, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    clean(ax, grid="y", ylabel="Share of the mean [%]")
    note(fig, "98% of the work is in the mesh layers, and the mesh is not spread over the ocean "
              "like the grid nodes. Grid nodes and work are exact; measured: GPU kernel time "
              f"excluding communication, mean of {comp.shape[0]} profiled rounds; every 95% CI is "
              f"within ±{share_h.max():.1f} percentage points (not drawn).")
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
    ax = fig.add_axes([0.72, 0.4, 0.24, 0.3])
    hi = w.max()
    for g, v in enumerate(w):
        ax.bar(g, v, width=0.65, color=OURS if v == hi else OTHER, **BAR_EDGE)
        if v < hi:
            ax.add_patch(plt.Rectangle((g - 0.325, v), 0.65, hi - v, fill=False,
                                       linestyle="--", edgecolor=MUTED))
    ax.axhline(hi, color=OURS, linewidth=1.5)
    ax.text(3.45, hi, " max", va="center", fontsize=16, color=OURS, weight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=14)
    ax.set_ylim(0, hi * 1.1)
    clean(ax, grid="y", ylabel="Modelled work [10³ edge updates]",
          title="Mesh level 0, Coordinate Bisection")
    ax.title.set_fontsize(16)
    ax.yaxis.label.set_fontsize(15)
    _layer_table(fig, [
        ("passes per step", [f"{int(model.uses[k])}" for k in LAYER_KEYS]),
        ("cost per edge  e", [f"{model.work_weights(k)[0]:.2f}" for k in LAYER_KEYS]),
        ("cost per node  v", [f"{model.work_weights(k)[1]:.2f}" for k in LAYER_KEYS]),
    ], y=0.26)
    note(fig, "Dashed: time the other GPUs wait. e, v: multiply-adds of the layer's networks "
              "relative to one mesh edge; grid–mesh edges (32 features) are cheap.")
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
    ax = fig.add_axes([0.27, 0.18, 0.66, 0.36])
    parts = []
    for k in ("rcb", "model_bands"):
        v = st[k]
        parts.append((NAMES[k], f["constant_ms"], f["span_us"] * v["span"] / 1e3,
                      f["traffic_us"] * v["traffic"] / 1e3))
    for y, (name, c, sp, tr) in zip((1, 0), parts):
        ax.barh(y, c, height=0.5, color="#d8d8d0", **BAR_EDGE)
        ax.barh(y, sp, left=c, height=0.5, color=OURS if y == 0 else OTHER, **BAR_EDGE)
        ax.barh(y, tr, left=c + sp, height=0.5, color=WARN, **BAR_EDGE)
        ax.text(c / 2, y, "fixed", ha="center", va="center", fontsize=17, color=INK)
        ax.text(c + sp / 2, y, f"span {sp:.0f} ms", ha="center", va="center",
                fontsize=20, color="white", weight="bold")
        ax.text(c + sp + tr + 8, y, f"traffic {tr:.1f} ms  →  {c + sp + tr:.0f} ms",
                va="center", fontsize=19, color=INK)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([p[0] for p in parts], fontsize=19)
    ax.set_xlim(0, 1000)
    ax.set_ylim(-0.5, 1.5)
    clean(ax, grid="x", xlabel="Predicted time per training step [ms]",
          ylabel="Partitioning strategy")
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
    ax = fig.add_axes([0.3, 0.19, 0.4, 0.55])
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
    ax.legend(frameon=False, fontsize=16, loc="upper left")
    clean(ax, grid="both", xlabel="Predicted time per training step [ms]",
          ylabel="Measured time per training step [ms]")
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


def s10b_waves_surf(out):
    """WAVES and SURF: a search that minimises the model's predicted step time."""
    sm = summary_10330()
    f, st = sm["fit"], sm["strategies"]

    def pred(k):
        return f["constant_ms"] + f["span_us"] * st[k]["span"] / 1e3 + f["traffic_us"] * st[k]["traffic"] / 1e3

    fig = slide(f"{WAVES} searches for the partition with the shortest predicted step time",
                f"{WAVES}: Workload-Aware slicing Via the Estimated Step-time   ·   "
                "SURF: Single-node Updates Refining the Frontier")
    arrow = dict(arrowstyle="-|>", color=MUTED, lw=2.2, mutation_scale=22)
    # The stages, each a strip along longitude through three layers
    rows = (("Ocean grid", 32, 70), ("Mesh level 0", 16, 150), ("Mesh level 1", 8, 260))
    start = [(0.25, 0.5, 0.75)] * 3
    tuned = [(0.22, 0.47, 0.78), (0.28, 0.53, 0.72), (0.25, 0.44, 0.81)]
    stages = [("Equal-Load Slices", "start: equal predicted work\nin every slice",
               "lon_bands_cost", start, False),
              (WAVES, "move each layer's borders\nwhile the predicted time falls",
               "model_bands", tuned, False),
              ("+ SURF", "move single nodes across a\nborder while the predicted\n"
               "time falls; borders can bend", "model_refined", tuned, True)]
    w, x0, gap = 0.2, 0.17, 0.08
    for i, (name, how, key, borders, surf) in enumerate(stages):
        x = x0 + i * (w + gap)
        ax = fig.add_axes([x, 0.24, w, 0.36])
        if surf:  # 2-D close-up of one border in one layer
            cols, nrows = 8, 5
            before = np.full(nrows, 4)  # straight border left by WAVES
            after = np.array([4, 5, 5, 3, 4])  # after single-node moves
            for r in range(nrows):
                for c in range(cols):
                    moved = (c < after[r]) != (c < before[r])
                    ax.scatter(c, r, s=230, color=GPU_COLOURS[1 if c < after[r] else 2],
                               edgecolors=INK if moved else "white",
                               linewidths=2.6 if moved else 0.8, zorder=3)
            ax.plot([3.5, 3.5], [-0.5, nrows - 0.5], color=MUTED, lw=1.8, linestyle=":",
                    zorder=1)
            xs, ys = [], []
            for r in range(nrows):
                xs += [after[r] - 0.5] * 2
                ys += [r - 0.5, r + 0.5]
            ax.plot(xs, ys, color=INK, lw=2.4, zorder=2)
            ax.set_xlim(-0.8, cols - 0.2)
            ax.set_ylim(-0.9, nrows - 0.1)
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")
        for r, (_, n, size) in enumerate(rows if not surf else ()):
            y = 2 - r
            lon = (np.arange(n) + 0.5) / n
            own = np.searchsorted(borders[r], lon)
            ax.scatter(lon, np.full(n, y), s=size, c=[GPU_COLOURS[o] for o in own],
                       edgecolors="white", linewidths=0.8, zorder=3)
            for b in borders[r]:
                ax.plot([b, b], [y - 0.3, y + 0.3], color=INK, lw=2, zorder=2)
        if not surf:
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.5, 2.5)
            ax.axis("off")
        if i == 1:  # where the close-up comes from
            ax.add_patch(matplotlib.patches.FancyBboxPatch(
                (0.42, 0.55), 0.22, 0.9, boxstyle="round,pad=0.01,rounding_size=0.04",
                facecolor="none", edgecolor=MUTED, lw=1.6, linestyle="--", zorder=4))
        if i == 0:
            for r, (label, _, _) in enumerate(rows):
                fig.text(x - 0.01, 0.24 + 0.36 * (2 - r + 0.5) / 3, label, ha="right",
                         va="center", fontsize=16, color=INK)
        fig.text(x, 0.69, name, fontsize=24, weight="bold", color=OURS if i else INK)
        fig.text(x, 0.645, f"predicted: {pred(key):.0f} ms", fontsize=21,
                 color=OURS if i else INK)
        fig.text(x, 0.215, how, fontsize=17, color=MUTED, va="top", linespacing=1.25)
        if i < 2:
            fig.add_artist(matplotlib.patches.FancyArrowPatch(
                (x + w + 0.015, 0.42), (x + w + gap - 0.015, 0.42),
                transform=fig.transFigure, **arrow))
    note(fig, "Predicted step time for the paper's model, 1°, 4 GPUs (Coordinate Bisection: "
              f"{pred('rcb'):.0f} ms). Schematic: strips along longitude through three layers and, "
              f"right, a close-up of one border (boxed); nodes coloured by GPU, dotted: the border before. The search needs no GPU runs; {WAVES} takes about 5 s.")
    save(fig, out, "10b-waves-surf.png")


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
              ("model_bands", f"2. {WAVES}", "each layer's borders tuned")]
    ax = fig.add_axes([0.33, 0.18, 0.6, 0.5])
    for y, (k, name, how) in zip((2, 1, 0), stages):
        t = pred(k)
        ax.barh(y, t, height=0.55, color=OURS if k == "model_bands" else OTHER, **BAR_EDGE)
        ax.text(t + 12, y, f"{t:.0f} ms", va="center", fontsize=24, color=INK,
                weight="bold" if k == "model_bands" else "normal")
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([f"{name}\n({how})" for _, name, how in stages], fontsize=18)
    ax.plot([floor, floor], [-0.45, 2.45], color=INK, linestyle="--", linewidth=2.5)
    ax.text(floor, 2.55, f"best possible: {floor:.0f} ms", ha="center", va="bottom",
            fontsize=22, color=INK, weight="bold")
    ax.set_xlim(0, 900)
    ax.set_ylim(-0.5, 2.95)
    clean(ax, grid="x", xlabel="Predicted time per training step [ms]",
          ylabel="Partitioning stage")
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


CI_STRATEGIES = ("ci-1deg", "ci-strategies")  # jobs 15800 and 15837: 10 rounds each


def strategy_runs(k):
    return run_medians(*CI_STRATEGIES, k)


def profile_runs(k):
    """(compute, communication) GPU kernel time per step [ms], arrays of shape
    (rounds, GPUs), from the 10-round profiling job (5 profiled steps per round)."""
    comp, comm = {}, {}
    for f in glob.glob(os.path.join(R, "ci-profile/ci-profile/*",
                                    f"*-{k}-rep*.json.profile-rank*.json")):
        r, g = map(int, re.search(r"-rep(\d+)\.json\.profile-rank(\d+)", f).groups())
        d = json.load(open(f))
        comp[r, g] = d["matrix multiply"] + d["other kernels"]
        comm[r, g] = d["communication (NCCL, incl. waiting)"]
    rounds, gpus = sorted({r for r, _ in comp}), sorted({g for _, g in comp})
    return tuple(np.array([[x[r, g] for g in gpus] for r in rounds]) for x in (comp, comm))


def ci_columns(a):
    """Per-column mean and 95% t-interval half-width of a (runs, columns) array."""
    from scipy import stats
    n = a.shape[0]
    return a.mean(0), stats.t.ppf(0.975, n - 1) * a.std(0, ddof=1) / np.sqrt(n)


def s14_result(out, rs):
    rcb, wav = strategy_runs("rcb"), strategy_runs("model_bands")
    r = ratio_ci(rcb, wav)
    fig = slide(f"{WAVES} cuts the step time by {100 * (1 - 1 / r[0]):.0f}% and balances "
                "memory almost perfectly", "Paper's model, 1°, 4 GPUs")
    ax = fig.add_axes([0.08, 0.2, 0.3, 0.52])
    for x, (k, runs) in enumerate((("rcb", rcb), ("model_bands", wav))):
        m, h, end = measured_bar(ax, x, runs, OURS if k == "model_bands" else OTHER, width=0.55,
                                 label=f"slide 14 {k}")
        ax.text(x, end + 15, f"{m:.0f}", ha="center", fontsize=20, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Coordinate\nBisection", WAVES], fontsize=17)
    ax.set_ylim(0, 950)
    ax.set_xlim(-0.6, 1.6)
    clean(ax, grid="y", ylabel=TIME_LABEL, title="Training step time")
    peaks = {}
    for k in ("rcb", "model_bands"):
        f = glob.glob(os.path.join(R, CI_STRATEGIES[0], CI_STRATEGIES[1], "*",
                                   f"*-{k}-rep1.json"))[0]
        peaks[k] = json.load(open(f))["peak_gib_per_rank"]
    first = None
    for i, k in enumerate(("rcb", "model_bands")):
        a = fig.add_axes([0.5 + i * 0.25, 0.2, 0.21, 0.52], sharey=first)
        first = first or a
        a.bar(np.arange(4), peaks[k], width=0.7, color=OURS if k == "model_bands" else OTHER,
              **BAR_EDGE)
        for g, v in enumerate(peaks[k]):
            a.text(g, v + 0.15, f"{v:.2f}", ha="center", fontsize=13, color=INK)
        a.set_xticks(range(4))
        a.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=14)
        a.set_ylim(0, 9.5)
        clean(a, grid="y", ylabel="Peak memory [GiB]" if i == 0 else None,
              title=f"Memory: {NAMES[k]}")
        a.title.set_fontsize(18)
        if i:
            a.tick_params(labelleft=False)
    spread = max(np.ptp(np.array([json.load(open(f))["peak_gib_per_rank"] for f in glob.glob(
        os.path.join(R, CI_STRATEGIES[0], CI_STRATEGIES[1], "*", f"*-{k}-rep*.json"))]), axis=0).max()
        for k in ("rcb", "model_bands")) * 1024
    note(fig, methods(len(rcb), "interleaved rounds from two jobs") + f" Speed-up {speedup(r)}, paired by round. Memory: "
              f"peak per GPU varies by at most {spread:.0f} MiB across the {len(rcb)} runs "
              "(shown: round 1).")
    save(fig, out, "14-result.png")


def s13_waiting(out):
    fig = slide("With Coordinate Bisection, three GPUs wait for the fourth",
                "Each GPU's time per step: computing vs. inside communication (mostly waiting)")
    first, sd = None, 0.0
    for i, k in enumerate(("rcb", "model_bands")):
        comp, comm = profile_runs(k)
        cm, mm = comp.mean(0), comm.mean(0)
        sd = max(sd, ci_columns(comp)[1].max(), ci_columns(comm)[1].max())  # widest 95% CI
        ax = fig.add_axes([0.09 + i * 0.46, 0.23, 0.41, 0.48], sharey=first)
        first = first or ax
        x = np.arange(4)
        ax.bar(x, cm, width=0.65, color=OURS if k == "model_bands" else OTHER, **BAR_EDGE)
        ax.bar(x, mm, bottom=cm, width=0.65, color=WARN, **BAR_EDGE)
        for xi, a, b in zip(x, cm, mm):
            ax.text(xi, a + b + 12, f"{b:.0f}", ha="center", fontsize=15, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=16)
        ax.set_ylim(0, 1050)
        clean(ax, grid="y", ylabel="GPU kernel time per step [ms]" if i == 0 else None,
              title=NAMES[k])
        if i:
            ax.tick_params(labelleft=False)
    fig.legend(handles=[matplotlib.patches.Patch(facecolor=c, label=l, **BAR_EDGE) for c, l in
                        ((OTHER, f"computing ({NAMES['rcb']})"), (OURS, f"computing ({WAVES})"),
                         (WARN, "communication and waiting"))],
               frameon=False, fontsize=16, loc="lower center", bbox_to_anchor=(0.5, 0.1), ncol=3)
    note(fig, f"Paper's model, 1°, 4 GPUs; GPU kernel time per step, mean of {comp.shape[0]} rounds "
              f"of 5 profiled steps; every 95% CI is within ±{sd:.1f} ms (not drawn). Communication kernels partly overlap computing. "
              "Labels: communication time [ms].")
    save(fig, out, "13-waiting.png")


def strategy_points(out, name, runs, subtitle, footnote, prefix=""):
    """Forest plot: each strategy's step time relative to WAVES, paired 95% CI."""
    keys = [k for k in runs if k != "model_bands"]
    wav = runs["model_bands"]
    diff = {k: [100 * (v - 1) for v in ratio_ci(runs[k], wav)] for k in keys}  # % slower
    faster = [k for k in keys if diff[k][2] < 0]
    title = prefix + (f"{WAVES} is at least as fast as every other strategy" if not faster else
                      f"{WAVES} is within {-min(diff[k][0] for k in faster):.0f}% of the fastest "
                      "strategy")
    fig = slide(title, subtitle)
    mean_ci(wav, f"{name} model_bands")  # normality check
    diff["model_bands"] = [0.0, 0.0, 0.0]  # the reference: 0% by definition
    order = sorted(diff, key=lambda k: diff[k][0], reverse=True)
    ax = fig.add_axes([0.3, 0.22, 0.6, 0.5])
    for y, k in enumerate(order):
        d, lo, hi = diff[k]
        ref = k == "model_bands"
        if not ref:
            mean_ci(runs[k], f"{name} {k}")  # normality check
        tie = lo <= 0 and not ref
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o",
                    color=OURS if k.startswith("model_") else OTHER, markersize=13,
                    markeredgecolor=INK, ecolor=INK, elinewidth=2.2, capsize=12, capthick=2.2,
                    zorder=3)
        if ref:  # zero-width CI [0, 0]: draw its cap over the marker so it stays visible
            ax.errorbar(d, y, xerr=[[0], [0]], fmt="none", ecolor=INK, elinewidth=2.2,
                        capsize=12, capthick=2.2, zorder=4)
            ax.annotate("0% (reference)", (0, y), xytext=(16, 0), textcoords="offset points",
                        va="center", fontsize=18, color=INK)
        else:
            ax.text(hi + 0.25, y, f"{d:+.1f}%" + (" (tie)" if tie else ""), va="center",
                    fontsize=18, color=MUTED if tie else INK)
    ax.axvline(0, color=OURS, linewidth=2, linestyle="--", zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[k] for k in order], fontsize=17)
    ax.set_xlim(-1.5, max(diff[k][2] for k in keys) + 3)
    ax.set_ylim(-0.6, len(order) - 0.4)
    clean(ax, grid="x", xlabel=f"Step time relative to {WAVES} [%]",
          ylabel="Partitioning strategy")
    note(fig, footnote)
    save(fig, out, name)


STRATEGY_KEYS = ("model_refined", "model_bands", "per_layer_geo_rcb", "mesh0_metis_unweighted",
                 "per_layer_rcb", "rcb")
def strategy_stats(n, jobs, timed=8, warmup=3):
    return (f"Each round runs every strategy once; {n} rounds from {jobs}. A strategy's time per "
            f"round: median of {timed} timed steps after {warmup} warm-up. Point: mean over rounds, "
            f"relative to {WAVES}. Bar: 95% CI, bootstrapped by resampling whole rounds.")


def s15_strategies(out, rs):
    runs = {k: strategy_runs(k) for k in STRATEGY_KEYS}
    strategy_points(out, "15-strategies.png", runs, "Paper's model, 1°, 4 GPUs",
                    strategy_stats(len(runs["model_bands"]), "two jobs") +
                    " Not shown: Index Chunks (PhysicsNeMo's default), 18% slower.")


def s15_strategies_025(out):
    runs = {k: run_medians("ci-025", "ci-q128-strategies", k) for k in STRATEGY_KEYS}
    jobs = len({j for j, _ in runs["model_bands"]})
    strategy_points(out, "15b-strategies-025.png", runs, "0.25°, hidden size 128, 4 GPUs",
                    strategy_stats(len(runs["model_bands"]),
                                   ["one job", "two jobs", "three jobs"][jobs - 1], 5, 2),
                    prefix="At 0.25°, too, ")


def s15c_memory(out):
    """Peak memory of the busiest GPU per strategy, both resolutions in one chart."""
    panels = (("1°, paper's model (hidden size 256)", "ci-1deg", "ci-strategies", GPU_COLOURS[0]),
              ("0.25°, hidden size 128", "ci-025", "ci-q128-strategies", GPU_COLOURS[1]))
    busiest, avg, spread, n = {}, {}, 0.0, {}
    for _, study, case, _ in panels:
        for k in STRATEGY_KEYS:
            a = np.array([json.load(open(f))["peak_gib_per_rank"] for f in glob.glob(
                os.path.join(R, study, case, "*", f"*-{k}-rep*.json"))])
            spread = max(spread, np.ptp(a.max(1)))
            busiest[study, k] = a.max(1).mean()
            avg.setdefault(study, a.mean())
            n[study] = len(a)
    # lowest at the top: sort by the mean over both resolutions
    order = sorted(STRATEGY_KEYS, key=lambda k: -np.mean([busiest[p[1], k] for p in panels]))
    fig = slide(f"With {WAVES} + SURF, the busiest GPU needs the least memory",
                "Peak memory of the busiest of the 4 GPUs; it decides whether a model fits")
    ax = fig.add_axes([0.25, 0.17, 0.62, 0.56])
    h = 0.36
    for y, k in enumerate(order):
        for j, (label, study, _, col) in enumerate(panels):
            v = busiest[study, k]
            yy = y + (0.5 - j) * h
            ax.barh(yy, v, height=h, color=col, label=label if y == 0 else None, **BAR_EDGE)
            ax.text(v + 0.1, yy, f"{v:.2f}", va="center", fontsize=15, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[k] for k in order], fontsize=17)
    ax.set_xlim(0, 9.5)
    ax.set_ylim(-0.6, len(order) - 0.4)
    clean(ax, grid="x", xlabel="Peak memory of the busiest GPU [GiB]",
          ylabel="Partitioning strategy")
    for t, k in zip(ax.get_yticklabels(), order):
        if k.startswith("model_"):
            t.set_color(OURS)
            t.set_fontweight("bold")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, fontsize=16, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2)
    note(fig, f"Mean over n = {n['ci-1deg']} runs (1°) and {n['ci-025']} runs (0.25°); the busiest GPU's peak varies by at "
              f"most {spread * 1024:.0f} MiB between runs. Every strategy uses the same memory on "
              f"average ({avg['ci-1deg']:.2f} GiB per GPU at 1°, {avg['ci-025']:.2f} GiB at 0.25°); "
              "they differ in how evenly they spread it. GPU memory: 11 GiB.")
    save(fig, out, "15c-memory.png")


def s16_capacity(out):
    fig = slide("Four GPUs train a model with a five times larger hidden size",
                "Largest hidden size (features per mesh node) that trains at 1°")
    ax = fig.add_axes([0.12, 0.18, 0.8, 0.55])
    vals = [64, 128, 256, 320]
    ax.bar(range(1, 5), vals, width=0.6, color=[OTHER, OTHER, OURS, OURS], **BAR_EDGE)
    for g, v in enumerate(vals, 1):
        ax.text(g, v + 6, f"{v}", ha="center", fontsize=22, color=INK)
    ax.axhline(256, color=MUTED, linestyle="--", linewidth=1.5)
    ax.text(0.55, 262, "paper's model (256)", fontsize=16, color=MUTED)
    ax.set_xticks(range(1, 5))
    ax.set_xlim(0.4, 4.6)
    ax.set_ylim(0, 360)
    clean(ax, grid="y", xlabel="Number of GPUs",
          ylabel="Largest hidden size that trains [features]")
    note(fig, f"Tested in steps of 32 to 64. On 3 GPUs hidden size 256 fits only with {WAVES}: "
              "Coordinate Bisection's busiest GPU runs out of memory (its limit is 192).")
    save(fig, out, "16-capacity.png")


def one_gpu_runs():
    """Runs of the original model and our code on one GPU, job 15804: 10 fresh
    launches each through the same launcher, alternating; keyed by launch
    number so original and ours pair up."""
    def runs(prefix, kind):
        r = runs_in(f"ci-1gpu/{prefix}-*/*/{prefix}-*-{kind}-rep1.json", by="launch")
        return {k.split("-")[-1]: v for k, v in r.items()}

    def peak(prefix):
        f = sorted(glob.glob(os.path.join(R, f"ci-1gpu/{prefix}-*/*/*-rep1.json")))[0]
        return max(json.load(open(f))["peak_gib_per_rank"])

    return {"original": (runs("orig", "original"), peak("orig")),
            "ours": (runs("ours", "launcher"), peak("ours"))}


def s17_one_gpu(out):
    runs = one_gpu_runs()
    r = ratio_ci(runs["original"][0], runs["ours"][0])
    fig = slide(f"On one GPU, our code already cuts the step time by {100 * (1 - 1 / r[0]):.0f}%",
                "Paper's model at hidden size 64 (the largest that fits), 1°, one GPU")
    bars = [("original", "Original model", OTHER), ("ours", "Our code", OURS)]
    ax = fig.add_axes([0.1, 0.18, 0.36, 0.52])
    for x, (k, name, col) in enumerate(bars):
        m, h, end = measured_bar(ax, x, runs[k][0], col, width=0.55, label=f"slide 17 {k}")
        ax.text(x, end + 15, f"{m:.0f}", ha="center", fontsize=20, color=INK)
    ax.set_ylim(0, 1000)
    ax2 = fig.add_axes([0.6, 0.18, 0.36, 0.52])
    for x, (k, name, col) in enumerate(bars):
        ax2.bar(x, runs[k][1], width=0.55, color=col, **BAR_EDGE)
        ax2.text(x, runs[k][1] + 0.15, f"{runs[k][1]:.2f}", ha="center", fontsize=20, color=INK)
    ax2.set_ylim(0, 9.2)
    for a, ylabel, title in ((ax, TIME_LABEL, "Training step time"),
                             (ax2, "Peak memory [GiB]", "Peak memory")):
        a.set_xticks([0, 1])
        a.set_xticklabels([b[1] for b in bars], fontsize=17)
        a.set_xlim(-0.6, 1.6)
        clean(a, grid="y", ylabel=ylabel, xlabel="Implementation", title=title)
    n = len(runs["ours"][0])
    note(fig, methods(n, "fresh launches through the same launcher, alternating") +
         f" Speed-up {speedup(r)}. Memory: identical in every run.")
    save(fig, out, "17-one-gpu.png")


def s17_scaling(out, rs):
    one = one_gpu_runs()["ours"][0]
    pts = {1: one}
    pts[2] = runs_in("ci-scaling-w64-2gpu/w64-2gpu-*/*/*-launcher-rep1.json", by="launch")
    pts.update({g: run_medians("ci-extra", f"ci-w64-{g}gpu", "model_bands") for g in (3, 4)})
    t1 = np.mean(list(one.values()))
    s4 = ratio_ci(one, pts[4], paired=False)
    fig = slide(f"4 GPUs make a training step {s4[0]:.1f}× shorter, communication included",
                "Hidden size 64 (the largest that fits on one GPU), WAVES; "
                f"base case: our code on 1 GPU, {t1:.0f} ms per step")
    ax = fig.add_axes([0.1, 0.23, 0.84, 0.48])
    gs = np.array(sorted(pts))
    stats = [mean_ci(pts[g], f"slide 18 {g} GPUs") for g in gs]
    means = np.array([m for m, _ in stats])
    ax.errorbar(gs, means, yerr=[h for _, h in stats], fmt="o-", color=OURS, markersize=8,
                linewidth=2, ecolor=INK, elinewidth=2.2, capsize=12, capthick=2.2, zorder=3,
                label="measured (mean, 95% CI)")
    xs = np.linspace(1, 4, 50)
    ax.plot(xs, t1 / xs, color=INK, linestyle="--", linewidth=1.5, zorder=2,
            label="perfect scaling (base / N)")
    for g, m in zip(gs, means):
        if g > 1:
            r, lo, hi = ratio_ci(one, pts[g], paired=False)
            txt = f"{m:.0f} ms\n{r:.2f}× [{lo:.2f}, {hi:.2f}]"
        else:
            txt = f"{m:.0f} ms (base)"
        ax.text(g + 0.07, m + 25, txt, fontsize=16, color=INK, va="bottom")
    ax.legend(frameon=False, fontsize=17, loc="upper right")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.7, 4.5)
    ax.set_ylim(0, t1 * 1.18)
    clean(ax, grid="y", xlabel="Number of GPUs", ylabel=TIME_LABEL)
    note(fig, f"1 and 2 GPUs: {len(one)} and {len(pts[2])} fresh launches; 3 and 4 GPUs: "
              f"{len(pts[3])} rounds in one process (models rebuilt in one process run at a different "
              "speed on 1 and 2 GPUs, not on 3 and 4). Run = median of 8 timed steps. Speed-up: ratio "
              "of means, 95% CI (bootstrap).")
    save(fig, out, "18-scaling.png")


def scaling_wide(out, name, series, title, subtitle, extra_note=""):
    """Strong scaling, one line per hidden size from the smallest GPU count it fits on:
    fresh launches, interleaved over the GPU counts."""
    fig = slide(title, subtitle)
    ax = fig.add_axes([0.08, 0.23, 0.66, 0.48])
    top, n = 0, set()
    for width, gs, col in series:
        p = {g: runs_in(f"ci-scaling-w{width}/w{width}-{g}gpu-*/*/*-launcher-rep1.json",
                        by="launch") for g in gs}
        n |= {len(v) for v in p.values()}
        base = gs[0]
        tb = np.mean(list(p[base].values()))
        st = [mean_ci(p[g], f"slide 18b w{width} {g} GPUs") for g in gs]
        ax.errorbar(gs, [m for m, _ in st], yerr=[h for _, h in st], fmt="o-", color=col,
                    markersize=8, linewidth=2.2, ecolor=INK, elinewidth=2.2, capsize=12,
                    capthick=2.2, zorder=3, label=f"hidden size {width}")
        xs = np.linspace(base, 4, 30)
        ax.plot(xs, tb * base / xs, color=col, linestyle="--", linewidth=1.5, zorder=2)
        lines = []
        for b in gs[:-1]:
            r, lo, hi = ratio_ci(p[b], p[4], paired=False)
            lines.append(f"{b} → 4: {r:.2f}× [{lo:.2f}, {hi:.2f}], {100 * r / (4 / b):.0f}%")
        ax.text(4.08, st[-1][0], "\n".join(lines), fontsize=15, color=INK, va="center")
        top = max(top, tb)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=17, loc="upper right", bbox_to_anchor=(1.0, 1.08))
    ax.set_xticks([2, 3, 4])
    ax.set_xlim(1.8, 4.05)
    ax.set_ylim(0, top * 1.2)
    clean(ax, grid="y", xlabel="Number of GPUs", ylabel=TIME_LABEL)
    note(fig, f"n = {min(n)} fresh launches per point, interleaved over the GPU counts; run = median "
              "of 8 timed steps after 3 warm-up. Labels \"a → 4\": speed-up from a to 4 GPUs, 95% CI "
              "(bootstrap), and efficiency (speed-up / ideal speed-up)." + extra_note)
    save(fig, out, name)


def s18b_scaling_w128(out):
    p = {g: runs_in(f"ci-scaling-w128/w128-{g}gpu-*/*/*-launcher-rep1.json", by="launch")
         for g in (2, 4)}
    r = ratio_ci(p[2], p[4], paired=False)[0]
    scaling_wide(out, "18b-scaling-w128.png", [(128, (2, 3, 4), OURS)],
                 f"At hidden size 128, going from 2 to 4 GPUs makes a step {r:.2f}× shorter",
                 "Hidden size 128 (the largest that fits on 2 GPUs), 1°, WAVES. "
                 "Dashed: perfect scaling from 2 GPUs")


def s18_rollout(out, rs):
    fig = slide("Split over 4 GPUs, the paper's 7-step training fits at 0.25°",
                "Training on 7-step forecasts keeps multi-day forecasts accurate; "
                "0.25° (675k grid points)")
    cap = 11.0  # GTX 1080 Ti
    pts = [("4 GPUs, 1 step", "ci-q128-ar1"), ("4 GPUs, 4 steps", "ci-q128-ar4"),
           ("4 GPUs, 7 steps", "ci-q128-ar7")]
    pts = [(name, max(json.load(open(glob.glob(os.path.join(
                R, "ci-extra", case, "*", f"{case}-model_refined-rep1.json"))[0]))["peak_gib_per_rank"]),
            mean_ci(run_medians("ci-extra", case, "model_refined"), f"slide 19 {case}"))
           for name, case in pts]
    ax = fig.add_axes([0.3, 0.18, 0.6, 0.53])
    ax.barh(3, cap, height=0.55, color="white", edgecolor=WARN, hatch="//", linewidth=1.5)
    ax.text(cap + 0.25, 3, "out of memory", va="center", fontsize=22, color=WARN,
            weight="bold")
    labels = ["1 GPU, 1 step"]
    for y, (name, peak, (t, h)) in zip((2, 1, 0), pts):
        ax.barh(y, peak, height=0.55, color=OURS if y == 0 else OTHER, **BAR_EDGE)
        ax.text(peak + 0.25, y, f"{peak:.1f}", va="center", fontsize=22, color=INK)
        labels.append(f"{name}\n{t / 1e3:.2f} s per step [{(t - h) / 1e3:.2f}, {(t + h) / 1e3:.2f}]")
    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels(labels, fontsize=16)
    ax.plot([cap, cap], [-0.45, 3.45], color=INK, linestyle="--", linewidth=2)
    ax.text(cap, 3.55, f"GPU memory: {cap:.0f} GiB", ha="center", va="bottom", fontsize=20,
            color=INK, weight="bold")
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 4.0)
    clean(ax, grid="x", xlabel="Peak memory per GPU [GiB]", ylabel="Configuration")
    note(fig, "1 GPU: the original model runs out of memory at hidden sizes 64, 96 and 128. 4 GPUs: "
              "hidden size 128, WAVES + SURF, checkpointing. Time: mean [95% CI] of 10 rounds (the "
              "first round is 2% slower in each configuration); memory varies by at most 6 MiB.")
    save(fig, out, "19-rollout.png")


def banner(fig, text):
    fig.text(0.5, 0.5, text,
             ha="center", va="center", fontsize=34, weight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#b3261e", alpha=0.92,
                       edgecolor="none"))


def gt_runs(k):
    """Graph Transformer, job 15864: 10 interleaved rounds, same setup as ci-1deg."""
    return run_medians("ci-transformer", "ci-gt", k)


def peak_round1(study, case, k):
    f = sorted(glob.glob(os.path.join(R, study, case, "*", f"*-{k}-rep1.json")))[0]
    return max(json.load(open(f))["peak_gib_per_rank"])


def s19_transformer(out, rs):
    in_, gt = strategy_runs("model_bands"), gt_runs("model_bands")
    r = ratio_ci(in_, gt, paired=False)
    mem = [peak_round1(*CI_STRATEGIES, "model_bands"), peak_round1("ci-transformer", "ci-gt", "model_bands")]
    fig = slide(f"The Graph Transformer trains {r[0]:.1f}× faster with "
                f"{100 * (1 - mem[1] / mem[0]):.0f}% less memory",
                "A small neural network per edge vs. projections per node and dot products per edge")
    for i, (ylabel, title) in enumerate(((TIME_LABEL, "Training step time"),
                                         ("Peak memory of the busiest GPU [GiB]", "Peak memory"))):
        ax = fig.add_axes([0.1 + i * 0.48, 0.2, 0.36, 0.5])
        for x, (runs, col) in enumerate(((in_, OTHER), (gt, OURS))):
            if i == 0:
                m, h, end = measured_bar(ax, x, runs, col, width=0.55, label=f"slide 21 {x}")
                ax.text(x, end + 15, f"{m:.0f}", ha="center", fontsize=20, color=INK)
            else:
                ax.bar(x, mem[x], width=0.55, color=col, **BAR_EDGE)
                ax.text(x, mem[x] * 1.03, f"{mem[x]:.1f}", ha="center", fontsize=20, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Interaction Network", "Graph Transformer"], fontsize=16)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 900 if i == 0 else 9)
        clean(ax, grid="y", ylabel=ylabel, xlabel="Architecture", title=title)
    note(fig, f"Paper's hidden sizes, 1°, 4 GPUs, {WAVES}. Interaction Network: n = {len(in_)} rounds "
              f"(two jobs); Graph Transformer: n = {len(gt)} rounds (one job); run = median of 8 "
              f"timed steps. Bar: mean; error bar: 95% CI (t). Speed-up {speedup(r)} (bootstrap, "
              "unpaired). Memory varies by at most 5 MiB across runs.")
    save(fig, out, "21-transformer.png")


def s20_transformer_partition(out, rs):
    bars = [("Interaction Network", ratio_ci(strategy_runs("rcb"), strategy_runs("model_bands"))),
            ("Graph Transformer", ratio_ci(gt_runs("rcb"), gt_runs("model_bands")))]
    fig = slide("For the Graph Transformer, the partition matters less",
                f"How much longer a step takes with Coordinate Bisection than with {WAVES} "
                "(paper's hidden sizes, 1°, 4 GPUs)")
    ax = fig.add_axes([0.14, 0.2, 0.76, 0.5])
    for x, (name, (g, lo, hi)) in enumerate(bars):
        ax.bar(x, 100 * (g - 1), width=0.5, color=OURS if x == 0 else OTHER, zorder=2, **BAR_EDGE)
        ax.errorbar(x, 100 * (g - 1), yerr=[[100 * (g - lo)], [100 * (hi - g)]], **ERR)
        ax.text(x, 100 * (hi - 1) + 0.4, f"+{100 * (g - 1):.1f}% [{100 * (lo - 1):.1f}, "
                f"{100 * (hi - 1):.1f}]", ha="center", fontsize=19, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([b[0] for b in bars], fontsize=18)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 14)
    clean(ax, grid="y", xlabel="Architecture",
          ylabel=f"Step time of Coordinate Bisection\nover {WAVES} [%]")
    note(fig, "Ratio of mean step times, 95% bootstrap CI over interleaved rounds (paired); "
              "n = 20 (Interaction Network) and 10 (Graph Transformer). The step-time model counts "
              "work per edge; the transformer's work is mostly per node.")
    save(fig, out, "22-transformer-partition.png")


def s20b_transformer_validation(out):
    """Validation history from the matched H128 accuracy study."""
    root = os.path.join(R, "accuracy-h128", "seed-42")
    cases = (
        ("Graph Transformer", "job-16218", "graph_transformer_full-physicsnemo-4r", OURS),
        ("Interaction Network", "job-16544", "interaction_network-physicsnemo-4r", OTHER),
    )
    fig = slide(
        "Transformer validation error remains lower with hidden dimension 128",
        "Validation MSE decreases for both models on the 0.25° analysis dataset",
    )
    fig.texts[0].set_fontsize(27)
    ax = fig.add_axes([0.13, 0.2, 0.78, 0.49])
    for label, job, case, color in cases:
        path = os.path.join(root, job, case, "epochs.csv")
        with open(path, newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in rows]
        values = [float(row["val_loss_standardized_mse"]) for row in rows]
        ax.plot(epochs, values, color=color, linewidth=3, marker="o",
                markersize=5, label=label)
    ax.set_xlim(0.5, 20.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    clean(ax, grid="y", xlabel="Training epoch [1]",
          ylabel="Standardized validation MSE [1]")
    ax.legend(frameon=False, fontsize=17, loc="upper right")
    note(fig, "0.25°, hidden size 128, 4 GPUs, 24-hour forecasts, 200-day dataset. One seed, "
              "28 validation windows. Interaction Network timed out in epoch 18.")
    save(fig, out, "22b-transformer-validation.png")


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
        ("Measurement", "5–20", "runs per configuration", ["run: median of its timed steps",
                                                            "rounds or fresh launches",
                                                            "mean with 95% CI"]),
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
    pn = run_medians("ci-backends", "ci-backends", "model_bands@physicsnemo")
    pp = run_medians("ci-backends", "ci-backends", "model_bands@p2p")
    r = ratio_ci(pp, pn)
    fig = slide(f"PhysicsNeMo's halo exchange is {100 * (r[0] - 1):.0f}% faster than our "
                "point-to-point version",
                "Paper's model, 1°, 4 GPUs, WAVES. PhysicsNeMo: NVIDIA's distributed-graph "
                "library")
    ax = fig.add_axes([0.3, 0.19, 0.4, 0.53])
    for x, (runs, col, name) in enumerate(((pn, OURS, "PhysicsNeMo"),
                                           (pp, OTHER, "Point-to-point"))):
        m, h, end = measured_bar(ax, x, runs, col, width=0.55, label=f"slide 20 {name}")
        ax.text(x, end + 15, f"{m:.0f}", ha="center", fontsize=20, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["PhysicsNeMo", "Point-to-point"], fontsize=17)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 850)
    clean(ax, grid="y", ylabel=TIME_LABEL, xlabel="Halo exchange")
    note(fig, methods(len(pn), "both backends interleaved in one process") +
         f" Point-to-point / PhysicsNeMo time, paired by round: {speedup(r)}. Both backends "
         "match one GPU to round-off.")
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
    rcb, wav = strategy_runs("rcb"), strategy_runs("model_bands")
    r = ratio_ci(rcb, wav)[0]
    gt_ms = np.mean(list(gt_runs("model_bands").values()))
    gt = ratio_ci(wav, gt_runs("model_bands"), paired=False)[0]
    mem = 1 - (peak_round1("ci-transformer", "ci-gt", "model_bands")
               / peak_round1(*CI_STRATEGIES, "model_bands"))
    wav_ms, rcb_ms = np.mean(list(wav.values())), np.mean(list(rcb.values()))
    peaks = np.array([json.load(open(f))["peak_gib_per_rank"] for f in glob.glob(os.path.join(
        R, "ci-025", "ci-q128-strategies", "*", "*-model_refined-rep*.json"))])
    spread_025 = 100 * (np.ptp(peaks, 1) / peaks.mean(1)).max()  # worst run
    cards = [
        ("5×", "larger hidden size\nfits on four GPUs",
         "than on one: 320 on 4 GPUs\nagainst 64 on one (paper's\nInteraction Network,\n"
         "11 GB GTX 1080 Ti)"),
        (f"{100 * (1 - 1 / r):.0f}%", "shorter training step\nwith WAVES",
         f"than with Coordinate\nBisection ({rcb_ms:.0f} → {wav_ms:.0f} ms;\npaper's model, 4 GPUs)"),
        (f"{np.ceil(10 * spread_025) / 10:.1f}%", f"memory spread\nwith {WAVES} + SURF",
         "between the fullest and\nemptiest GPU, as a share\nof the mean (0.25°,\n"
         "hidden size 128, 4 GPUs)"),
        (f"{gt:.1f}×", "faster training step:\nGraph Transformer",
         f"than the paper's Interaction\nNetwork ({wav_ms:.0f} → {gt_ms:.0f} ms), with\n"
         f"{100 * mem:.0f}% less GPU memory\n(paper's hidden sizes, 4 GPUs)"),
    ]
    w, gap = 0.225, 0.014
    for i, (big, head, text) in enumerate(cards):
        x = 0.027 + i * (w + gap)
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (x, 0.12), w, 0.62, boxstyle="round,pad=0.005,rounding_size=0.015",
            transform=fig.transFigure, facecolor="#f2f3ec", edgecolor="none"))
        fig.text(x + 0.015, 0.52, big, fontsize=80, weight="bold", color=OURS)
        fig.text(x + 0.015, 0.47, head, fontsize=22, weight="bold", color=INK, va="top")
        fig.text(x + 0.015, 0.33, text, fontsize=17, color=MUTED, va="top")
    save(fig, out, "23-takeaways.png")


def main():
    global DECK
    from matplotlib.backends.backend_pdf import PdfPages
    out = sys.argv[1]
    deck = sys.argv[2] if len(sys.argv) > 2 else DECK_PATH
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
    s10b_waves_surf(out)
    s11_waves(out, graph)
    s12_layers(out, graph, model)
    s13_waiting(out)
    s14_result(out, rs)
    s15_strategies(out, rs)
    s15_strategies_025(out)
    s15c_memory(out)
    s16_capacity(out)
    s17_one_gpu(out)
    s17_scaling(out, rs)
    s18b_scaling_w128(out)
    s18_rollout(out, rs)
    s05_backends(out, rs)
    s19_transformer(out, rs)
    s20_transformer_partition(out, rs)
    s20b_transformer_validation(out)
    s21_takeaways(out, rs)


if __name__ == "__main__":
    main()
