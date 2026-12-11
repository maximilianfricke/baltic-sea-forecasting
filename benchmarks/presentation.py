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

def s02_problem(out, rs):
    fig = slide("One GPU fits only a quarter of the paper's model",
                "Mesh width that trains on one GTX 1080 Ti (11 GB), 1° ocean data")
    ax = fig.add_axes([0.25, 0.25, 0.62, 0.45])
    ax.barh([1, 0], [64, 256], height=0.5, color=[OURS, OTHER])
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["Fits on one GPU", "Paper's model"], fontsize=22)
    for y, v in ((1, 64), (0, 256)):
        ax.text(v + 4, y, f"width {v}", va="center", fontsize=22, color=INK)
    ax.set_xlim(0, 300)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    ink_labels(ax, size=22)
    note(fig, "Width 96 already runs out of memory on one GPU. At 0.25° nothing fits.")
    save(fig, out, "02-problem.png")


def s04_framework(out):
    fig = slide("Each GPU owns part of the graph and computes the messages into its nodes",
                "Before every layer, GPUs fetch copies of the remote senders they need (the halo)")
    ax = fig.add_axes([0.05, 0.12, 0.9, 0.66])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis("off")
    rng = np.random.default_rng(3)
    left = rng.uniform([0.8, 1], [6.8, 7], (12, 2))
    right = rng.uniform([9.2, 1], [15.2, 7], (12, 2))
    ax.axvline(8, color=MUTED, linestyle="--", linewidth=1.5)
    ax.text(4, 7.6, "GPU 1", ha="center", fontsize=22, color=GPU_COLOURS[0], weight="bold")
    ax.text(12, 7.6, "GPU 2", ha="center", fontsize=22, color=GPU_COLOURS[1], weight="bold")
    # local edges
    for pts, c in ((left, GPU_COLOURS[0]), (right, GPU_COLOURS[1])):
        for i in range(len(pts)):
            d = np.linalg.norm(pts - pts[i], axis=1)
            for j in np.argsort(d)[1:3]:
                ax.plot(*zip(pts[i], pts[j]), color=c, alpha=0.35, linewidth=1.5)
        ax.scatter(pts[:, 0], pts[:, 1], s=180, color=c, zorder=3, edgecolors="white")
    # cut edges: GPU 1's border nodes send to GPU 2; halo copies on GPU 2's side
    senders = left[np.argsort(-left[:, 0])[:3]]
    for s_ in senders:
        target = right[np.argmin(np.linalg.norm(right - s_, axis=1))]
        halo = np.array([8.6, s_[1]])
        ax.annotate("", xy=halo, xytext=s_, arrowprops=dict(
            arrowstyle="->", color=MUTED, linestyle=":", linewidth=1.5))
        ax.scatter(*halo, s=180, facecolors="white", edgecolors=GPU_COLOURS[0],
                   linewidths=2.5, zorder=3)
        ax.plot(*zip(halo, target), color=GPU_COLOURS[1], linewidth=2)
    ax.text(8.6, 0.4, "halo copies\n(fetched each layer)", ha="center",
            fontsize=16, color=INK)
    note(fig, "Gradients are averaged across GPUs once per step. The result matches "
              "one GPU to round-off (float64 errors < 2e-13, both architectures).")
    save(fig, out, "04-framework.png")


def s05_maps(out, graph):
    fig = slide("The partition decides who works how much, and who talks to whom",
                "Ocean grid cells coloured by the GPU that owns them (paper's model, 4 GPUs)")
    lonlat = graph.layers[0].lon_lat
    for i, (strategy, title) in enumerate((("rcb", NAMES["rcb"]),
                                          ("model_bands", WAVES))):
        own = owners("scaling-1deg/w256-4gpu", strategy, graph)[0]
        ax = fig.add_axes([0.02 + i * 0.49, 0.08, 0.47, 0.7])
        for g in range(4):
            m = own == g
            ax.scatter(lonlat[m, 0], lonlat[m, 1], s=1.2, color=GPU_COLOURS[g],
                       linewidths=0, rasterized=True)
            c = np.median(lonlat[m], axis=0)
            ax.text(c[0], c[1], f"GPU {g + 1}", ha="center", va="center",
                    fontsize=15, weight="bold", color=INK,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        ax.set_title(title, fontsize=22, color=OURS if strategy == "model_bands" else INK,
                     loc="left", weight="bold")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-80, 90)
        ax.set_aspect("equal")
        ax.axis("off")
    note(fig, "Only the grid layer is shown; the three mesh layers are split too, "
              "(WAVES may move each layer's borders separately).")
    save(fig, out, "05-maps.png")


def s06_imbalance(out, graph, model):
    fig = slide("The old default gives one GPU 10% more work",
                "Modelled work per GPU per training step, Coordinate Bisection, paper's model")
    own = owners("scaling-1deg/w256-4gpu", "rcb", graph)
    _, total = per_gpu_work(graph, model, own, 4)
    total = total / 1e6
    ax = fig.add_axes([0.12, 0.15, 0.8, 0.58])
    ax.bar(range(4), total, width=0.6, color=[OTHER] * 4)
    hi = int(np.argmax(total))
    ax.bar(hi, total[hi], width=0.6, color="#b06a3b")
    ax.axhline(total.mean(), color=INK, linestyle="--", linewidth=1.5)
    ax.text(3.45, total.mean(), " even split", va="center", fontsize=16, color=INK)
    for g, v in enumerate(total):
        ax.text(g, v + 0.01 * total.max(), f"{100 * (v / total.mean() - 1):+.0f}%",
                ha="center", fontsize=18, color=INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)], fontsize=18, color=INK)
    ax.set_ylim(0, total.max() * 1.12)
    ax.set_ylabel("million weighted edge updates", fontsize=15, color=MUTED)
    clean(ax, grid="y")
    note(fig, "All GPUs wait for the busiest one at every layer, so the step runs at "
              "the speed of the GPU with the most work.")
    save(fig, out, "06-imbalance.png")


def s07_model(out, graph, model):
    fig = slide("Step time = fixed cost + span + halo traffic",
                "Span: the slowest GPU's work, layer by layer. Halo traffic: copies the "
                "busiest GPU receives.")
    own = owners("scaling-1deg/w256-4gpu", "rcb", graph)
    per_set, _ = per_gpu_work(graph, model, own, 4)
    shown = [("m2m 0", "Mesh level 0"), ("m2m 1", "Mesh level 1"),
             ("g2m", "Grid → mesh"), ("m2g", "Mesh → grid")]
    for i, (key, label) in enumerate(shown):
        w = per_set[key] / 1e6
        ax = fig.add_axes([0.06 + i * 0.235, 0.2, 0.19, 0.5])
        cols = [OTHER] * 4
        cols[int(np.argmax(w))] = "#b06a3b"
        ax.bar(range(4), w, color=cols, width=0.7)
        ax.set_title(label, fontsize=18, color=INK, loc="left")
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{g + 1}" for g in range(4)], fontsize=14)
        ax.set_xlabel("GPU", fontsize=14, color=MUTED)
        ax.set_yticks([])
        clean(ax, grid=None)
        ax.spines["left"].set_visible(False)
    fig.text(0.06, 0.1, "Span adds up the highlighted bar of every layer (the step waits for it).",
             fontsize=18, color=INK)
    note(fig, "Work per edge and per node is weighted by the size of each layer's networks; "
              "4 of the 9 layer types shown, Coordinate Bisection, paper's model.")
    save(fig, out, "07-model.png")


def s08_prediction(out):
    s = json.load(open(glob.glob(os.path.join(
        R, "partitioning/paper-model-1deg-paper-mesh/*/summary.json"))[0]))
    f, rows_ = s["fit"], s["strategies"]
    fig = slide("The model predicts measured step times within 5 ms",
                f"18 partitions of the paper's model on 4 GPUs (R² = {f['r2']:.2f})")
    ax = fig.add_axes([0.3, 0.13, 0.42, 0.66])
    pred, meas = {}, {}
    for k, v in rows_.items():
        pred[k] = f["constant_ms"] + f["span_us"] * v["span"] / 1e3 + f["traffic_us"] * v["traffic"] / 1e3
        meas[k] = v["time_ms"]
    lo, hi = min(min(pred.values()), min(meas.values())) - 15, max(max(pred.values()), max(meas.values())) + 15
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.5)
    for k in rows_:
        c = OURS if k == "model_bands" else OTHER
        ax.scatter(pred[k], meas[k], s=140, color=c, edgecolors="white", linewidths=2, zorder=3)
    for k, dx, dy in (("model_bands", 14, -26), ("rcb", 16, -14), ("chunks", -16, 6)):
        ax.annotate(NAMES[k], (pred[k], meas[k]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=17,
                    color=OURS if k == "model_bands" else INK,
                    ha="left" if dx > 0 else "right", weight="bold" if k == "model_bands" else "normal")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted (ms per step)", fontsize=17, color=MUTED)
    ax.set_ylabel("Measured (ms per step)", fontsize=17, color=MUTED)
    clean(ax, grid="both")
    ax.spines["left"].set_visible(True)
    note(fig, "Includes 7 deliberately bad partitions (skewed or scrambled) to test the model "
              "outside the strategies it was built from.")
    save(fig, out, "08-prediction.png")


def s09_waves(out):
    """How WAVES works, with the model's predictions for each stage."""
    sm = json.load(open(glob.glob(os.path.join(
        R, "partitioning/paper-model-1deg-paper-mesh/*/summary.json"))[0]))
    f, st = sm["fit"], sm["strategies"]

    def pred(k):
        return f["constant_ms"] + f["span_us"] * st[k]["span"] / 1e3 + f["traffic_us"] * st[k]["traffic"] / 1e3

    floor = f["constant_ms"] + f["span_us"] * st["rcb"]["span_ideal"] / 1e3 + f["traffic_us"] * min(
        v["traffic"] for v in st.values()) / 1e3
    fig = slide(f"{WAVES}: move slice borders until the predicted step time stops falling",
                "Predicted step time of the paper's model on 4 GPUs at each stage")
    stages = [("Coordinate Bisection", "the old default", pred("rcb"), OTHER),
              ("1. Equal-Load Slices", "one set of longitude borders,\nequal measured load per GPU",
               pred("lon_bands_cost"), OTHER),
              (f"2. {WAVES}", "move each layer's borders,\nkeep moves the model likes;\n4 starting rotations",
               pred("model_bands"), OURS)]
    for i, (name, how, t, c) in enumerate(stages):
        x = 0.06 + i * 0.31
        fig.patches.append(plt.Rectangle((x, 0.3), 0.27, 0.42, transform=fig.transFigure,
                                         facecolor="white", edgecolor=c, linewidth=3))
        fig.text(x + 0.015, 0.65, name, fontsize=22, weight="bold",
                 color=OURS if c == OURS else INK)
        fig.text(x + 0.015, 0.61, how, fontsize=17, color=MUTED, va="top")
        fig.text(x + 0.015, 0.34, f"{t:.0f} ms predicted", fontsize=24, color=INK)
        if i < 2:
            fig.text(x + 0.283, 0.51, "→", fontsize=40, color=MUTED, va="center")
    fig.text(0.06, 0.17, f"Best any partition could do under the model: {floor:.0f} ms "
             "(perfect balance, smallest halo).", fontsize=20, color=INK)
    note(fig, "Span is the part being balanced; the halo term keeps borders short. "
              "About 5 s to compute at 1°.")
    save(fig, out, "09-waves.png")


def s10_result(out, rs):
    rcb = row(rs, "scaling-1deg", "w256-4gpu", "rcb")
    wav = row(rs, "scaling-1deg", "w256-4gpu", "model_bands")
    fig = slide(f"{WAVES} trains 10% faster and balances memory almost perfectly",
                "Paper's model, 1°, 4 GPUs")
    ax = fig.add_axes([0.07, 0.15, 0.36, 0.58])
    ax.bar([0, 1], [rcb["median"], wav["median"]], width=0.55, color=[OTHER, OURS])
    for x, v in ((0, rcb["median"]), (1, wav["median"])):
        ax.text(x, v + 12, f"{v:.0f} ms", ha="center", fontsize=22, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([NAMES["rcb"], WAVES], fontsize=17, color=INK)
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
    ax2.set_xticklabels([NAMES["rcb"], WAVES], fontsize=17, color=INK)
    ax2.set_ylim(0, 9.8)
    ax2.set_yticks([])
    ax2.set_title("Peak memory, one bar per GPU", fontsize=20, color=MUTED, loc="left")
    clean(ax2, grid=None)
    ax2.spines["left"].set_visible(False)
    note(fig, "Median of 3 interleaved runs each; same total work, same total memory.")
    save(fig, out, "10-result.png")


def s11_waiting(out):
    fig = slide("Why it is faster: no GPU waits for a straggler",
                "Time each GPU spends in communication per step (halo exchange incl. waiting)")
    ax = fig.add_axes([0.25, 0.2, 0.68, 0.5])
    for y, k in ((1, "rcb"), (0, "model_bands")):
        vals = []
        for f in sorted(glob.glob(os.path.join(
                R, "breakdown/bd-w256-4gpu/*", f"*-{k}-rep1.json.profile-rank*.json"))):
            vals.append(json.load(open(f))["communication (NCCL, incl. waiting)"])
        c = OURS if k == "model_bands" else OTHER
        ax.plot([min(vals), max(vals)], [y, y], color=c, linewidth=3, alpha=0.5)
        ax.scatter(vals, [y] * len(vals), s=320, color=c, edgecolors="white", linewidths=2, zorder=3)
        ax.text(max(vals) + 10, y, f"{min(vals):.0f}–{max(vals):.0f} ms", va="center",
                fontsize=20, color=INK)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([NAMES["rcb"], WAVES], fontsize=20, color=INK)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, 480)
    ax.set_xlabel("ms per step in communication (one dot per GPU)", fontsize=16, color=MUTED)
    clean(ax)
    ax.tick_params(left=False)
    ink_labels(ax, size=20)
    note(fig, "With Coordinate Bisection the GPU with the most work waits least; the other "
              "three wait for it at every halo exchange.")
    save(fig, out, "11-waiting.png")


def s12_strategies(out, rs):
    fig = slide(f"{WAVES} is at least as fast as every other strategy",
                "Paper's model, 1°, 4 GPUs, time per training step")
    keys = ["model_refined", "model_bands", "per_layer_geo_rcb", "mesh0_metis_unweighted",
            "per_layer_rcb", "rcb"]
    vals = [row(rs, "scaling-1deg", "w256-4gpu", k)["median"] for k in keys]
    order = np.argsort(vals)
    ax = fig.add_axes([0.3, 0.12, 0.62, 0.64])
    for y, i in enumerate(order[::-1]):
        k = keys[i]
        c = OURS if k.startswith("model_") else OTHER
        ax.barh(y, vals[i], height=0.6, color=c)
        ax.text(vals[i] + 5, y, f"{vals[i]:.0f} ms", va="center", fontsize=18, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([NAMES[keys[i]] for i in order[::-1]], fontsize=19, color=INK)
    ax.set_xlim(0, 880)
    ax.set_xticks([])
    clean(ax, grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)
    ink_labels(ax, size=19)
    note(fig, "The top four differ by less than the run-to-run variation (up to 5%). "
              "Index Chunks, the naive baseline, is 18% slower (backup).")
    save(fig, out, "12-strategies.png")


def s13_capacity(out):
    fig = slide("Four GPUs train a model five times wider",
                "Largest mesh width that trains, 1° (paper's model: 256)")
    ax = fig.add_axes([0.12, 0.15, 0.8, 0.6])
    vals = [64, 128, 256, 320]
    ax.bar(range(4), vals, width=0.6, color=[OTHER, OTHER, OURS, OURS])
    for g, v in enumerate(vals):
        ax.text(g, v + 6, f"{v}", ha="center", fontsize=24, color=INK)
    ax.axhline(256, color=MUTED, linestyle="--", linewidth=1.5)
    ax.text(-0.45, 262, "paper's model", fontsize=16, color=MUTED)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["1 GPU", "2 GPUs", "3 GPUs", "4 GPUs"], fontsize=20, color=INK)
    ax.set_yticks([])
    ax.set_ylim(0, 360)
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    note(fig, f"On 3 GPUs width 256 fits only with {WAVES}: Coordinate Bisection's "
              "busiest GPU runs out of memory (its limit is 192).")
    save(fig, out, "13-capacity.png")


def s14_scaling(out, rs):
    fig = slide("3× faster on 4 GPUs, until communication takes over",
                "Width 64, measured time per training step, split into GPU compute and the rest")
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
        ax.bar(x, t - a, bottom=a, width=0.55, color="#b06a3b",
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
    note(fig, "Compute halves with each doubling of GPUs; on 4 GPUs the rest "
              "(mostly halo exchange) is half the step.")
    save(fig, out, "14-scaling.png")


def s15_rollout(out, rs):
    fig = slide("The paper's training setup runs on four student GPUs",
                "0.25°, paper's layers at half width, 4 GPUs: rollout steps per training step")
    pts = [(1, row(rs, "scaling-025", "q128-4gpu", "model_refined")),
           (4, row(rs, "settings-extra", "q128-ar4", "model_refined")),
           (7, row(rs, "settings-extra", "q128-ar7", "model_refined"))]
    ax = fig.add_axes([0.12, 0.15, 0.78, 0.6])
    for x, (ar, r) in enumerate(pts):
        c = OURS if ar == 7 else OTHER
        ax.bar(x, r["median"] / 1e3, width=0.55, color=c)
        ax.text(x, r["median"] / 1e3 + 0.12, f"{r['median'] / 1e3:.1f} s, {r['peak']:.1f} GiB",
                ha="center", fontsize=20, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1 step", "4 steps", "7 steps (paper)"], fontsize=20, color=INK)
    ax.set_ylabel("seconds per training step", fontsize=16, color=MUTED)
    ax.set_ylim(0, 6)
    clean(ax, grid="y")
    note(fig, "Time grows linearly with rollout length; gradient checkpointing keeps memory "
              "almost flat (+0.3 GiB per step).")
    save(fig, out, "15-rollout.png")


def s16_transformer(out, rs):
    in_ = row(rs, "scaling-1deg", "w256-4gpu", "model_bands")
    gt = row(rs, "transformer", "w256-4gpu", "model_bands")
    fig = slide("The Graph Transformer needs half the time and memory",
                f"Same widths and layers, 1°, 4 GPUs, {WAVES}")
    for i, (metric, unit, scale) in enumerate((("median", "ms per step", 1),
                                              ("peak", "GiB per GPU", 1))):
        ax = fig.add_axes([0.08 + i * 0.47, 0.15, 0.38, 0.58])
        v = [in_[metric], gt[metric]]
        ax.bar([0, 1], v, width=0.55, color=[OTHER, OURS])
        for x, y in enumerate(v):
            ax.text(x, y * 1.03, f"{y:.0f} ms" if metric == "median" else f"{y:.1f} GiB",
                    ha="center", fontsize=22, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Interaction\nNetwork", "Graph\nTransformer"], fontsize=17, color=INK)
        ax.set_yticks([])
        ax.set_ylim(0, max(v) * 1.2)
        ax.set_title("Time per training step" if i == 0 else "Peak memory per GPU",
                     fontsize=20, color=MUTED, loc="left")
        clean(ax, grid=None)
        ax.spines["left"].set_visible(False)
    note(fig, "The transformer has no per-edge networks. Speed only: forecast quality "
              "is not compared here.")
    save(fig, out, "16-transformer.png")


def s17_transformer_partition(out, rs):
    fig = slide("For the transformer, the partition barely matters",
                f"Speed-up of {WAVES} over Coordinate Bisection, paper's widths, 4 GPUs")
    g = []
    for study in ("scaling-1deg", "transformer"):
        g.append(row(rs, study, "w256-4gpu", "rcb")["median"]
                 / row(rs, study, "w256-4gpu", "model_bands")["median"] - 1)
    ax = fig.add_axes([0.12, 0.15, 0.78, 0.6])
    ax.bar([0, 1], [100 * x for x in g], width=0.55, color=[OURS, OTHER])
    for x, v in enumerate(g):
        ax.text(x, 100 * v + 0.3, f"{100 * v:.0f}%", ha="center", fontsize=26, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Interaction Network", "Graph Transformer"], fontsize=20, color=INK)
    ax.set_yticks([])
    ax.set_ylim(0, 14)
    clean(ax, grid=None)
    ax.spines["left"].set_visible(False)
    note(fig, "The step-time model counts work per edge; the transformer's work sits on "
              "nodes, so balancing edges matters less.")
    save(fig, out, "17-transformer-partition.png")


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
        "Hardware: one node, 4× GTX 1080 Ti (11 GB each)",
        "Model: Njord (Graph-EFM), 6 processor layers, paper's width ratios",
        "Data: global ocean, 1° (42k cells) and 0.25° (675k cells)",
        "Measured: training step; every strategy 3× interleaved, shuffled",
        "Reported: median step time, peak memory per GPU"])
    s04_framework(out)
    s05_maps(out, graph)
    s06_imbalance(out, graph, model)
    s07_model(out, graph, model)
    s08_prediction(out)
    s09_waves(out)
    s10_result(out, rs)
    s11_waiting(out)
    s12_strategies(out, rs)
    s13_capacity(out)
    s14_scaling(out, rs)
    s15_rollout(out, rs)
    s16_transformer(out, rs)
    s17_transformer_partition(out, rs)
    text_slide(out, "18-takeaways.png", "Takeaways", [
        f"1. A step-time model (span + halo traffic) predicts training time;",
        f"    {WAVES}, which minimises it, trains 10% faster with balanced memory.",
        "2. Four GPUs train a 5× wider model; speed-up is capped by communication.",
        "3. The paper's 7-step training runs on four student GPUs.",
        "4. For the Graph Transformer the partition barely matters."])


if __name__ == "__main__":
    main()
