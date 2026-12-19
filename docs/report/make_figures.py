"""Figures and checked numbers for the project report.

Run from the repository root:
    python docs/report/make_figures.py

Reuses the loaders and statistics of benchmarks/presentation.py, so every
number matches the slides. Writes one-column vector PDFs to
docs/report/fig-*.pdf and prints every number the report cites.
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.getcwd())
import benchmarks.presentation as P  # noqa: E402

OUT = "docs/report"
W = 3.35  # one column of the spconf template, inches
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
})
INK, MUTED, GRID = "#1f1f1c", "#6b6b63", "#e4e4dc"
OURS, OTHER, WARN = P.OURS, P.OTHER, P.WARN
BLUE, ORANGE = P.GPU_COLOURS[0], P.GPU_COLOURS[1]
FACTS = []


def fact(label, value):
    FACTS.append((label, value))


def boot_ci(runs, label="", n=20000):
    """Mean over runs with a 95% percentile-bootstrap interval (no normality
    assumption, Hoefler & Belli rule 6); also records the Shapiro-Wilk check."""
    P.mean_ci(runs, label)
    x = np.asarray(list(runs.values()), float)
    rng = np.random.default_rng(0)
    boot = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return x.mean(), lo, hi


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    preview = os.environ.get("PREVIEW_DIR")
    if preview:  # PNG copies for checking the layout
        fig.savefig(os.path.join(preview, name[:-4] + ".png"), dpi=300, bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)


# --- Fig. 1: ownership and halo, schematic ------------------------------------
def fig_halo():
    pos = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 0.5), 4: (1, 1.5),
           5: (2, 0.5), 6: (2, 1.5), 7: (3, 0), 8: (3, 1), 9: (3, 2)}
    owner = {n: 0 if n < 5 else 1 for n in pos}
    edges = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (3, 4), (3, 5), (4, 6), (4, 5),
             (5, 6), (5, 7), (5, 8), (6, 8), (6, 9), (7, 8), (8, 9)]
    col = {0: P.GPU_COLOURS[0], 1: P.GPU_COLOURS[1]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 1.25), gridspec_kw={"width_ratios": [1.15, 1]})
    for a, b in edges:
        cut = owner[a] != owner[b]
        ax.plot(*zip(pos[a], pos[b]), color=INK if cut else MUTED, linewidth=0.9 if cut else 0.6,
                linestyle="--" if cut else "-", zorder=1)
    for n, (x, y) in pos.items():
        ax.scatter(x, y, s=42, color=col[owner[n]], edgecolors=INK, linewidths=0.5, zorder=2)
    ax.axvline(1.5, color=MUTED, linewidth=0.6, linestyle=":")
    ax.text(0.5, 2.45, "GPU A", ha="center", fontsize=7, color=col[0])
    ax.text(2.5, 2.45, "GPU B", ha="center", fontsize=7, color=col[1])
    ax.set_title("(a) Partition; dashed: cut edges", fontsize=7, pad=3)
    halo = sorted({a if owner[a] == 0 else b for a, b in edges if owner[a] != owner[b]})
    for a, b in edges:
        if owner[a] == 1 and owner[b] == 1 or (a in halo and owner[b] == 1) or (b in halo and owner[a] == 1):
            bx.plot(*zip(pos[a], pos[b]), color=MUTED, linewidth=0.6, zorder=1)
    for n, (x, y) in pos.items():
        if owner[n] == 1:
            bx.scatter(x, y, s=42, color=col[1], edgecolors=INK, linewidths=0.5, zorder=2)
        elif n in halo:
            bx.scatter(x, y, s=42, facecolors="white", edgecolors=col[0], linewidths=1.1,
                       linestyle="--", zorder=2)
    bx.text(1.0, 0.12, "halo: copies\nof A's nodes", fontsize=6.3, color=col[0], ha="center",
            va="top")
    bx.set_title("(b) What GPU B stores", fontsize=7, pad=3)
    for a in (ax, bx):
        a.set_xlim(-0.35 if a is ax else 0.55, 3.35)
        a.set_ylim(-0.6, 2.7)
        a.set_aspect("equal")
        a.axis("off")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig-halo.pdf")


# --- Fig. 2: mesh level 0 under Coordinate Bisection and WAVES -----------------
def fig_maps(graph, model):
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.05))
    for ax, k in zip(axes, ("rcb", "model_bands")):
        own = P.owners(P.PAPER, k, graph)
        layer = graph.layers[1]
        ll = layer.lon_lat
        for g in range(4):
            m = own[1] == g
            ax.scatter(ll[m, 0], ll[m, 1], s=0.25, color=P.GPU_COLOURS[g], linewidths=0,
                       rasterized=False)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-80, 90)
        ax.set_aspect("equal")
        ax.axis("off")
        imb = {li: P.layer_imbalance(graph, model, own, li) for li in range(4)}
        for li in range(4):
            fact(f"layer imbalance {k} node set {li}", f"{100 * imb[li]:+.1f}%")
        ax.set_title(f"{P.NAMES[k]} (busiest GPU {100 * imb[1]:+.1f}%)", fontsize=6.5, pad=2)
    save(fig, "fig-maps.pdf")


# --- Fig. 3: per-GPU compute and communication time ---------------------------
def fig_waiting(graph, model):
    fig, ax = plt.subplots(figsize=(W, 1.55))
    x = np.arange(4)
    widest = 0.0
    for j, k in enumerate(("rcb", "model_bands")):
        comp, comm = P.profile_runs(k)
        cm, mm = comp.mean(0), comm.mean(0)
        widest = max(widest, P.ci_columns(comp)[1].max(), P.ci_columns(comm)[1].max())
        xs = x + (j - 0.5) * 0.38
        col = OURS if k == "model_bands" else OTHER
        ax.bar(xs, cm, width=0.34, color=col, edgecolor=INK, linewidth=0.4,
               label=f"compute, {P.NAMES[k]}")
        ax.bar(xs, mm, bottom=cm, width=0.34, color=WARN, edgecolor=INK, linewidth=0.4,
               label="communication incl. waiting" if j else None)
        fact(f"profile {k} compute per GPU [ms]", np.round(cm).astype(int).tolist())
        fact(f"profile {k} communication per GPU [ms]", np.round(mm).astype(int).tolist())
        fact(f"profile {k} rounds", comp.shape[0])
    fact("profile widest 95% CI half-width [ms]", round(widest, 1))
    own = P.owners(P.PAPER, "rcb", graph)
    _, total = P.per_gpu_work(graph, model, own, 4)
    comp, _ = P.profile_runs("rcb")
    share = 100 * comp / comp.mean(1, keepdims=True)
    fact("CB cost-model work share per GPU [%]", np.round(100 * total / total.mean()).astype(int).tolist())
    fact("CB measured compute share per GPU [%]", np.round(share.mean(0)).astype(int).tolist())
    fact("CB measured share widest CI [pp]", round(P.ci_columns(share)[1].max(), 2))
    fact("CB grid nodes per GPU", np.bincount(own[0], minlength=4).tolist())
    ax.set_xticks(x)
    ax.set_xticklabels([f"GPU {g + 1}" for g in range(4)])
    ax.set_ylabel("GPU time per step [ms]")
    ax.set_ylim(0, 1000)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.0, columnspacing=0.8, handletextpad=0.4, fontsize=6.3)
    style(ax)
    save(fig, "fig-waiting.pdf")


# --- Fig. 4: the step-time model predicts strategies it was not fitted on -----
def fig_model():
    sm = P.summary_10330()
    f, st = sm["fit"], sm["strategies"]
    keys = list(st)
    X = np.array([[1, st[k]["span"] / 1e3, st[k]["traffic"] / 1e3] for k in keys])
    t = np.array([st[k]["time_ms"] for k in keys])
    syn = np.array([k.startswith("syn_") for k in keys])
    c, *_ = np.linalg.lstsq(X[syn], t[syn], rcond=None)
    pred = X @ c
    err = t[~syn] - pred[~syn]
    rel = err / t[~syn]
    fact("fit (all 18): const, span us, traffic us, R2, rms",
         (round(f["constant_ms"], 1), round(f["span_us"], 3), round(f["traffic_us"], 3),
          round(f["r2"], 3), round(f["rms_ms"], 1)))
    fact("fit (artificial only): const, span us, traffic us", tuple(np.round(c, 3)))
    fact("real strategies: n, rms rel err %, rms err ms, max err ms",
         (int((~syn).sum()), round(100 * np.sqrt((rel ** 2).mean()), 2),
          round(np.sqrt((err ** 2).mean()), 1), round(abs(err).max(), 1)))
    fact("errors by strategy (measured - predicted) ms",
         {k: round(float(e), 1) for k, e in zip(np.array(keys)[~syn], err)})

    def full(k):
        return f["constant_ms"] + f["span_us"] * st[k]["span"] / 1e3 + f["traffic_us"] * st[k]["traffic"] / 1e3

    for k in ("rcb", "lon_bands_cost", "model_bands", "model_refined", "chunks"):
        fact(f"10330 {k}: predicted / measured ms; span term; traffic term",
             (round(full(k), 1), round(st[k]["time_ms"], 1),
              round(f["span_us"] * st[k]["span"] / 1e3, 1),
              round(f["traffic_us"] * st[k]["traffic"] / 1e3, 1)))
    floor = f["constant_ms"] + f["span_us"] * st["rcb"]["span_ideal"] / 1e3 + f["traffic_us"] * min(
        v["traffic"] for v in st.values()) / 1e3
    fact("best possible predicted ms", round(floor, 1))
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.62))
    lo, hi = min(t.min(), pred.min()) - 10, max(t.max(), pred.max()) + 10
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.7)
    ax.scatter(pred[syn], t[syn], s=14, facecolors="white", edgecolors=OTHER, linewidths=0.9,
               zorder=3, label="fitted (artificial)")
    ax.scatter(pred[~syn], t[~syn], s=14, color=OTHER, edgecolors="white", linewidths=0.4,
               zorder=3, label="predicted (real)")
    i = keys.index("model_bands")
    ax.scatter(pred[i], t[i], s=18, color=OURS, edgecolors="white", linewidths=0.4, zorder=4)
    for k, dx, dy in (("model_bands", 6, -9), ("rcb", 6, -5), ("chunks", -5, 2)):
        j = keys.index(k)
        ax.annotate(P.NAMES[k], (pred[j], t[j]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.5, color=OURS if k == "model_bands" else INK,
                    ha="left" if dx > 0 else "right")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.2)
    ax.set_xlabel("Predicted step time [ms]")
    ax.set_ylabel("Measured step time [ms]")
    style(ax, grid="both")
    save(fig, "fig-model.pdf")


# --- Fig. 5: all strategies against WAVES at both resolutions ------------------
def fig_strategies():
    keys = ("model_refined", "per_layer_geo_rcb", "per_layer_rcb", "mesh0_metis_unweighted", "rcb")
    sets = [("1°, paper's model (hidden size 256)", {k: P.strategy_runs(k) for k in ("model_bands",) + keys}, BLUE, -0.16),
            ("0.25°, hidden size 128", {k: P.run_medians("ci-025", "ci-q128-strategies", k)
                                        for k in ("model_bands",) + keys}, ORANGE, 0.16)]
    fig, ax = plt.subplots(figsize=(W, 1.75))
    for label, runs, col, off in sets:
        wav = runs["model_bands"]
        fact(f"strategies [{label}] n rounds", len(wav))
        fact(f"strategies [{label}] WAVES mean ms", round(P.mean_ci(wav, label + " WAVES")[0], 1))
        for y, k in enumerate(keys):
            r, lo, hi = P.ratio_ci(runs[k], wav)
            d, l, h = 100 * (r - 1), 100 * (lo - 1), 100 * (hi - 1)
            P.mean_ci(runs[k], f"{label} {k}")
            fact(f"strategies [{label}] {k}: mean ms, +% [CI]",
                 (round(np.mean(list(runs[k].values())), 1), round(d, 2), round(l, 2), round(h, 2)))
            ax.errorbar(d, len(keys) - 1 - y + off, xerr=[[d - l], [h - d]], fmt="o", color=col,
                        markersize=3.2, elinewidth=0.9, capsize=2, capthick=0.9,
                        label=label if y == 0 else None)
    ax.axvline(0, color=OURS, linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([P.NAMES[k] for k in reversed(keys)])
    ax.set_xlabel("Step time relative to WAVES [%]")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(-1, 12)
    style(ax, grid="x")
    save(fig, "fig-strategies.pdf")


# --- Fig. 6: step time and memory per GPU from 1 to 4 GPUs ---------------------
def peak_table():
    """Busiest GPU's peak memory [GiB], WAVES runs (1 GPU: our code), by width and GPUs."""
    out = {}
    for f in glob.glob(os.path.join(P.R, "**", "*-rep*.json"), recursive=True):
        try:
            d = json.load(open(f))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(d, dict) or "peak_gib_per_rank" not in d:
            continue
        if (d.get("mode"), d.get("ar_steps_train"), d.get("batch_size"),
                d.get("grad_checkpointing"), d.get("architecture"), d.get("impl")) != (
                "train", 1, 1, True, "interaction_network", "parallel"):
            continue
        if d["ranks"] > 1 and d.get("partition") != "model_bands":
            continue
        key = (d["graph"], d["hidden_dim"], d["ranks"])
        out.setdefault(key, []).append(max(d["peak_gib_per_rank"]))
    return {k: (float(np.mean(v)), len(v)) for k, v in out.items()}


def fig_scaling():
    one = P.one_gpu_runs()
    pts64 = {1: one["ours"][0],
             2: P.runs_in("ci-scaling-w64-2gpu/w64-2gpu-*/*/*-launcher-rep1.json", by="launch")}
    pts64.update({g: P.run_medians("ci-extra", f"ci-w64-{g}gpu", "model_bands") for g in (3, 4)})
    pts128 = {g: P.runs_in(f"ci-scaling-w128/w128-{g}gpu-*/*/*-launcher-rep1.json", by="launch")
              for g in (2, 3, 4)}
    r1 = P.ratio_ci(one["original"][0], one["ours"][0])
    fact("1 GPU original / ours ms, ratio [CI], n",
         (round(np.mean(list(one["original"][0].values())), 1), round(np.mean(list(one["ours"][0].values())), 1),
          tuple(round(v, 3) for v in r1), len(one["ours"][0])))
    fact("1 GPU peak GiB original / ours", (round(one["original"][1], 2), round(one["ours"][1], 2)))
    peaks = peak_table()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 1.6))
    for width, pts, col in ((64, pts64, BLUE), (128, pts128, ORANGE)):
        gs = sorted(pts)
        st = [boot_ci(pts[g], f"scaling w{width} {g}") for g in gs]
        m = np.array([a for a, _, _ in st])
        base = gs[0]
        for g in gs[1:]:
            r = P.ratio_ci(pts[base], pts[g], paired=False)
            fact(f"scaling w{width}: {base}->{g} GPUs speed-up [CI], efficiency",
                 (tuple(round(v, 3) for v in r), round(r[0] * base / g, 3)))
        fact(f"scaling w{width} means ms by GPUs", dict(zip(gs, np.round(m, 1))))
        fact(f"scaling w{width} runs by GPUs", {g: len(pts[g]) for g in gs})
        ax.errorbar(gs, m, yerr=[[a - l for a, l, _ in st], [h - a for a, _, h in st]], fmt="o-", color=col, markersize=3,
                    linewidth=1, elinewidth=0.8, capsize=2, label=f"hidden size {width}")
        xs = np.linspace(base, 4, 30)
        ax.plot(xs, m[0] * base / xs, color=col, linestyle=":", linewidth=0.9)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Step time [ms]")
    ax.set_ylim(0, 800)
    ax.legend(frameon=False, loc="lower left", handlelength=1.4)
    style(ax)
    for width, col in ((64, BLUE), (128, ORANGE), (256, OURS)):
        gs = [g for g in (1, 2, 3, 4) if ("global_cluster_paper_1deg", width, g) in peaks]
        mem = np.array([peaks["global_cluster_paper_1deg", width, g][0] for g in gs])
        n = [peaks["global_cluster_paper_1deg", width, g][1] for g in gs]
        A = np.c_[1 / np.array(gs, float), np.ones(len(gs))]
        (a, c), *_ = np.linalg.lstsq(A, mem, rcond=None)
        fact(f"memory w{width} 1deg busiest GiB by GPUs (n)", {g: (round(v, 2), k) for g, v, k in zip(gs, mem, n)})
        fact(f"memory w{width} fit a/N + c: a, c, implied 1-GPU", (round(a, 2), round(c, 2), round(a + c, 2)))
        bx.plot(gs, mem, "o", color=col, markersize=3)
        xs = np.linspace(1, 4, 40)
        bx.plot(xs, a / xs + c, color=col, linewidth=0.8, linestyle="-" if gs[0] == 1 else ":")
        bx.text(4.12, mem[-1], f"H{width}", color=col, fontsize=6.5, va="center")
    for width in (64, 128):
        gs = [g for g in (1, 2, 3, 4) if ("global_cluster_analysis", width, g) in peaks]
        mem = [peaks["global_cluster_analysis", width, g][0] for g in gs]
        if len(gs) >= 2:
            A = np.c_[1 / np.array(gs, float), np.ones(len(gs))]
            (a, c), *_ = np.linalg.lstsq(A, np.array(mem), rcond=None)
            fact(f"memory w{width} 0.25deg busiest GiB by GPUs; fit a, c",
                 ({g: round(v, 2) for g, v in zip(gs, mem)}, round(a, 2), round(c, 2)))
    fact("memory w320 4 GPUs", peaks.get(("global_cluster_paper_1deg", 320, 4)))
    bx.axhline(11, color=WARN, linewidth=0.8)
    bx.text(1.0, 11.3, "GPU memory (11 GiB)", color=WARN, fontsize=6.3, ha="left", va="bottom")
    bx.set_xticks([1, 2, 3, 4])
    bx.set_xlim(0.8, 4.6)
    bx.set_ylim(0, 16)
    bx.set_xlabel("GPUs")
    bx.set_ylabel("Peak memory, busiest GPU [GiB]")
    style(bx)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig-scaling.pdf")


def other_facts():
    pn = P.run_medians("ci-backends", "ci-backends", "model_bands@physicsnemo")
    pp = P.run_medians("ci-backends", "ci-backends", "model_bands@p2p")
    fact("backends PhysicsNeMo / p2p ms, p2p/pn [CI], n",
         (round(np.mean(list(pn.values())), 1), round(np.mean(list(pp.values())), 1),
          tuple(round(v, 4) for v in P.ratio_ci(pp, pn)), len(pn)))
    wav = P.strategy_runs("model_bands")
    rcb = P.strategy_runs("rcb")
    fact("1deg CB / WAVES ms, ratio [CI]", (round(np.mean(list(rcb.values())), 1),
                                           round(np.mean(list(wav.values())), 1),
                                           tuple(round(v, 4) for v in P.ratio_ci(rcb, wav))))
    gt = P.gt_runs("model_bands")
    gtr = P.gt_runs("rcb")
    fact("GT WAVES ms, IN/GT ratio [CI] (unpaired)", (round(np.mean(list(gt.values())), 1),
                                                      tuple(round(v, 3) for v in P.ratio_ci(wav, gt, paired=False))))
    fact("GT CB/WAVES ratio [CI]", tuple(round(v, 4) for v in P.ratio_ci(gtr, gt)))
    fact("GT peak GiB round1 / IN", (round(P.peak_round1("ci-transformer", "ci-gt", "model_bands"), 2),
                                     round(P.peak_round1(*P.CI_STRATEGIES, "model_bands"), 2)))
    for case in ("ci-q128-ar1", "ci-q128-ar4", "ci-q128-ar7"):
        r = P.run_medians("ci-extra", case, "model_refined")
        f = glob.glob(os.path.join(P.R, "ci-extra", case, "*", f"{case}-model_refined-rep1.json"))[0]
        b = boot_ci(r, case)
        fact(f"rollout {case}: mean ms [boot CI], peak GiB, n",
             ((round(b[0], 1), round(b[1], 1), round(b[2], 1)),
              round(max(json.load(open(f))["peak_gib_per_rank"]), 2), len(r)))
    # 1-GPU breakdown of our code (profiler categories), hidden size 64
    for f in glob.glob(os.path.join(P.R, "breakdown-1gpu/bd-w64-1gpu/*/*.profile-rank0.json")):
        fact("1 GPU (ours) profile categories ms", {k: round(v, 1) for k, v in json.load(open(f)).items()
                                                   if isinstance(v, (int, float))})


def main():
    from neural_lam.graph_viewer.costs import CostModel
    from neural_lam.graph_viewer.graph import load_viewer_graph
    graph = load_viewer_graph(*P.GRAPH)
    model = CostModel.load(P.COST)
    fact("graph node sets", [len(layer) for layer in graph.layers])
    fact("graph edge sets", {es.name: es.edge_index.shape[1] for es in graph.edge_sets})
    fact("cost model uses (passes) / exchanges", (dict(model.uses), dict(model.exchanges)))
    fig_halo()
    fig_maps(graph, model)
    fig_waiting(graph, model)
    fig_model()
    fig_strategies()
    fig_scaling()
    other_facts()
    uniq = dict(P.NORMALITY)
    p = np.array(list(uniq.values()))
    fact("Shapiro-Wilk: configurations, rejected at 5%", (len(p), int((p < 0.05).sum())))
    fact("Shapiro-Wilk rejected labels", [l for l, v in uniq.items() if v < 0.05])
    for label, value in FACTS:
        print(f"{label}: {value}")


if __name__ == "__main__":
    main()
