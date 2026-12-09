"""Slide figures from an ``analyse.py`` summary (16:9, slide style of the
partition study).

    python -m benchmarks.partitioning.figures SUMMARY.json OUT_DIR "SETUP TEXT" [HALO_DIM]

HALO_DIM is the width of the exchanged node features (default: the summary's
hidden size). The paper model exchanges 128-wide grid and mesh features even
though its hidden size is 256.
"""

# Standard library
import json
import os
import sys

# Third-party
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HIGHLIGHT, NEUTRAL = "#4f5b1a", "#7d7d72"
INK, MUTED, GRID = "#1f1f1c", "#6b6b63", "#e4e4dc"
DEFAULT = "rcb"  # main's default strategy, marked in the figures


def is_model(key):
    return key.startswith("model_")


def colour(key):
    return HIGHLIGHT if is_model(key) else NEUTRAL


def page(title, subtitle):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig = plt.figure(figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor("white")
    fig.text(0.045, 0.93, title, fontsize=30, weight="bold", color=INK)
    fig.text(0.045, 0.875, subtitle, fontsize=17, color=MUTED)
    return fig


def footer(fig, lines):
    for i, line in enumerate(lines):
        fig.text(0.045, 0.075 - 0.03 * i, line, fontsize=12.5, color=MUTED)


def style(ax):
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=13)


def _spread(ys, gap):
    """Positions >= gap apart, as close as possible to ys (sorted input)."""
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    excess = (out[-1] - ys[-1]) / 2 if out else 0
    return [y - excess for y in out]


def column_labels(ax, points, gap, outliers=()):
    """Label points from two columns beside the cluster, with leader lines.

    ``points``: list of (x, y, text, key). Points left of the cluster's
    middle are labelled from a column on the left (right-aligned), the rest
    from a column on the right; ``outliers`` keys are labelled in place.
    Widens the x limits so the columns fit."""
    log = ax.get_xscale() == "log"
    fx = np.log10 if log else (lambda v: v)
    ix = (lambda v: 10**v) if log else (lambda v: v)
    cluster = [p for p in points if p[3] not in outliers]
    xs = [fx(p[0]) for p in cluster]
    lo, hi = min(xs), max(xs)
    mid = (lo + hi) / 2
    pad = 0.04 * (hi - lo)
    sides = {
        "left": sorted([p for p in cluster if fx(p[0]) < mid], key=lambda p: p[1]),
        "right": sorted([p for p in cluster if fx(p[0]) >= mid], key=lambda p: p[1]),
    }
    texts = []
    for side, group in sides.items():
        if not group:
            continue
        ys = _spread([p[1] for p in group], gap)
        x0 = lo - pad if side == "left" else hi + pad
        for (x, y, text, key), ly in zip(group, ys):
            texts.append(ax.annotate(
                text, (x, y), (ix(x0), ly),
                ha="right" if side == "left" else "left", va="center",
                fontsize=14, color=INK,
                weight="bold" if is_model(key) else "normal",
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8,
                                alpha=0.6, shrinkA=2, shrinkB=6),
            ))
    for x, y, text, key in points:
        if key in outliers:
            right = fx(x) < mid
            texts.append(ax.annotate(
                text, (x, y), (8 if right else -8, 0), textcoords="offset points",
                ha="left" if right else "right", va="center", fontsize=14,
                color=INK))
    # Widen the x range until every label fits
    fig = ax.figure
    for _ in range(3):
        fig.canvas.draw()
        box = ax.get_window_extent()
        inv = ax.transData.inverted()
        left = min(t.get_window_extent().x0 for t in texts)
        right = max(t.get_window_extent().x1 for t in texts)
        x_left = inv.transform((min(left, box.x0) - 10, 0))[0]
        x_right = inv.transform((max(right, box.x1) + 10, 0))[0]
        ax.set_xlim(x_left, x_right)


def box_figure(s, out, setup):
    rows = s["strategies"]
    order = sorted(rows, key=lambda k: rows[k]["time_ms"])[::-1]
    best_time = min(rows, key=lambda k: rows[k]["time_ms"])
    best_mem = min(rows, key=lambda k: rows[k]["peak_gib"])
    fig = page(
        "Training step time and peak memory by partitioning strategy",
        f"Measured training step on main, ranked by {s.get('stat', 'mean')} "
        "step time. Lower is better; bold: best; green: model-optimised.",
    )
    ax1 = fig.add_axes([0.245, 0.17, 0.46, 0.64])
    ax2 = fig.add_axes([0.75, 0.17, 0.205, 0.64], sharey=ax1)
    all_steps = np.concatenate([rows[k]["step_ms"] for k in rows])
    lo, hi = np.percentile(all_steps, [0.5, 99.5])
    for i, k in enumerate(order):
        c = colour(k)
        steps = rows[k]["step_ms"]
        ax1.boxplot(
            steps, positions=[i], orientation="horizontal", widths=0.5,
            whis=1.5, patch_artist=True, showfliers=True,
            boxprops=dict(facecolor=c, edgecolor=c, alpha=0.28, linewidth=0),
            medianprops=dict(color=c, linewidth=3),
            whiskerprops=dict(color=c, linewidth=2),
            capprops=dict(color=c, linewidth=2),
            flierprops=dict(marker="o", markersize=4, markerfacecolor=c,
                            markeredgecolor="none", alpha=0.6),
        )
        mu = rows[k]["time_ms"]
        ax1.plot([mu], [i], marker="D", markersize=9, color="white",
                 markeredgecolor=INK, markeredgewidth=1.5, zorder=4)
        ax1.text(min(np.percentile(steps, 75) + 0.02 * (hi - lo), hi), i + 0.36,
                 f"{s.get('stat', 'mean')} {mu:.1f} ms", ha="left", va="center", fontsize=13,
                 color=INK, weight="bold" if k == best_time else "normal")
        p = rows[k]["peak_gib"]
        ax2.plot([p], [i], "o", markersize=13, color=c,
                 markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax2.text(p, i + 0.36, f"{p:.2f}", ha="center", va="center",
                 fontsize=13, color=INK,
                 weight="bold" if k == best_mem else "normal")
    pad = 0.06 * (hi - lo)
    ax1.set_xlim(lo - pad, hi + 3 * pad)
    peaks = [rows[k]["peak_gib"] for k in rows]
    mpad = max(0.05, 0.15 * (max(peaks) - min(peaks)))
    ax2.set_xlim(min(peaks) - mpad, max(peaks) + mpad)
    ax1.set_xlabel("Time per training step (ms)", color=MUTED, fontsize=15)
    ax2.set_xlabel("Peak memory per GPU (GiB)", color=MUTED, fontsize=15)
    ax2.tick_params(axis="y", left=False, labelleft=False)
    for ax in (ax1, ax2):
        ax.set_ylim(-0.6, len(order) - 0.4)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0, labelsize=15, colors=INK)
    ax1.set_yticks(np.arange(len(order)))
    ax1.set_yticklabels([rows[k]["name"] for k in order], fontsize=15)
    for label, k in zip(ax1.get_yticklabels(), order):
        label.set_color(HIGHLIGHT if is_model(k) else INK)
        if is_model(k):
            label.set_weight("bold")
    runs = sorted({rows[k]["runs"] for k in rows})
    per_run = rows[order[0]]["steps"] // rows[order[0]]["runs"]
    footer(fig, [
        f"Box: middle half of all measured steps ({per_run} per run, "
        f"{runs[0]}{'' if len(runs) == 1 else '–' + str(runs[-1])} interleaved runs per "
        "strategy), line: median, diamond: " + s.get("stat", "mean") + ", whiskers: 1.5 × IQR. "
        "Outliers beyond the axis are not drawn.",
        setup,
    ])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def scatter_figure(s, out, setup, x_key, title, subtitle, xlabel, log=False,
                   note=""):
    # Synthetic partitions exist to spread the fit; they clutter these plots.
    rows = {k: v for k, v in s["strategies"].items()
            if not k.startswith("syn_")}
    fig = page(title, subtitle)
    ax = fig.add_axes([0.09, 0.17, 0.86, 0.64])
    x = {k: rows[k][x_key] for k in rows}
    if x_key == "span":
        x = {k: v / 1e3 for k, v in x.items()}
    elif x_key == "traffic":  # MB per step per sample, fp32
        hidden = s.get("halo_dim") or s.get("hidden_dim", 256)
        x = {k: v * hidden * 4 / 1e6 for k, v in x.items()}
    t = {k: rows[k]["time_ms"] for k in rows}
    keys = list(rows)

    def linear(keys_):
        xs_ = np.array([x[k] for k in keys_])
        ts_ = np.array([t[k] for k in keys_])
        slope, icpt = np.polyfit(xs_, ts_, 1)
        res = ts_ - (icpt + slope * xs_)
        return slope, icpt, 1 - res @ res / ((ts_ - ts_.mean()) @ (ts_ - ts_.mean()))

    lo, hi = min(x.values()), max(x.values())
    if log:
        ax.set_xscale("log")
        grid_x = np.geomspace(lo / 1.5, hi * 1.5, 200)
        pad = 0
    else:
        pad = 0.06 * (hi - lo)
        grid_x = np.linspace(lo - pad, hi + pad, 50)
    without = [k for k in keys if k != "chunks"]
    for keys_, ls, label in ((keys, "-", f"all {len(keys)}"),
                             (without, "--", "without node-ID chunks")):
        if len(keys_) < 3 or len(keys_) == len(keys) and ls == "--":
            continue
        slope, icpt, r2 = linear(keys_)
        # The all-strategy fit on the log axis shows its curvature over the
        # whole range; other fit lines stay within their data
        data_x = [x[k] for k in keys_]
        line_x = grid_x
        if not (log and ls == "-"):
            inside = (grid_x >= min(data_x) / (1.1 if log else 1) - pad) & (
                grid_x <= max(data_x) * (1.1 if log else 1) + pad)
            line_x = grid_x[inside]
        ax.plot(line_x, icpt + slope * line_x, ls, color=MUTED, linewidth=1.5,
                zorder=1, label=f"linear fit, {label}:  $R^2$ = {r2:.2f}")
    for k in keys:
        rm = rows[k]["run_means_ms"]
        ax.scatter([x[k]] * len(rm), rm, s=22, color=colour(k), alpha=0.45,
                   edgecolors="none", zorder=2)
        ax.scatter([x[k]], [t[k]], s=170, color=colour(k), edgecolors="white",
                   linewidths=2, zorder=3)
    ts = list(t.values())
    tpad = 0.08 * (max(ts) - min(ts))
    ax.set_ylim(min(ts) - 2 * tpad, max(ts) + 2 * tpad)
    if log:
        ax.set_xlim(lo / 1.6, hi * 2.2)
    else:
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.3 * (hi - lo))
    column_labels(ax, [(x[k], t[k], f"{rows[k]['name']}  {t[k]:.1f} ms", k)
                       for k in keys], gap=0.042 * (max(ts) - min(ts) + 4 * tpad),
                  outliers=[k for k in keys if t[k] > np.median(ts) + 10])
    if log:
        ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200)
                 if lo / 1.6 <= t <= hi * 2.2]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
    ax.legend(loc="upper left" if log else "lower right", frameon=False,
              fontsize=15, handlelength=2.5)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=15)
    ax.set_ylabel(f"Time per training step, {s.get('stat', 'mean')} (ms)", color=MUTED, fontsize=15)
    style(ax)
    footer(fig, [
        f"Large dot: {s.get('stat', 'mean')} of all measured steps; small "
        "dots: individual runs. "
        + note,
        setup,
    ])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def model_figure(s, out, setup):
    rows, f = s["strategies"], s["fit"]
    fig = page(
        "Span and halo traffic predict step time on main",
        r"$\mathit{time}$ = " f"{f['constant_ms']:.1f} ms + {f['span_us']:.2f} µs × "
        r"$\mathit{span}$" f" + {f['traffic_us']:.2f} µs × " r"$\mathit{traffic}$"
        f",  fitted on all {len(rows)} strategies:  $R^2$ = {f['r2']:.3f}, "
        f"RMS error {f['rms_ms']:.1f} ms",
    )
    ax = fig.add_axes([0.09, 0.17, 0.5, 0.64])
    pred = {
        k: f["constant_ms"] + f["span_us"] * 1e-3 * r["span"]
        + f["traffic_us"] * 1e-3 * r["traffic"]
        for k, r in rows.items()
    }
    meas = {k: r["time_ms"] for k, r in rows.items()}
    lo = min(min(pred.values()), min(meas.values()))
    hi = max(max(pred.values()), max(meas.values()))
    pad = 0.06 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "-", color=MUTED,
            linewidth=1.2, zorder=1)
    for k in rows:
        ax.scatter([pred[k]], [meas[k]], s=150, color=colour(k),
                   edgecolors="white", linewidths=2, zorder=3)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted step time (ms)", color=MUTED, fontsize=15)
    ax.set_ylabel("Measured step time (ms)", color=MUTED, fontsize=15)
    style(ax)
    order = sorted(rows, key=lambda k: meas[k])
    fig.text(0.63, 0.79, "measured − predicted", fontsize=14, color=MUTED)
    step = min(0.045, 0.56 / max(len(order), 1))
    size = 14 if step >= 0.04 else 12
    for i, k in enumerate(order):
        y = 0.75 - i * step
        fig.text(0.63, y, rows[k]["name"], fontsize=size,
                 color=HIGHLIGHT if is_model(k) else INK,
                 weight="bold" if is_model(k) else "normal")
        fig.text(0.95, y, f"{meas[k] - pred[k]:+.1f} ms", fontsize=size,
                 color=INK, ha="right")
    footer(fig, [
        "span: edge and node updates on the critical path (slowest GPU per "
        "operation); traffic: halo node copies received by the busiest GPU. "
        "Both from the cost model.",
        setup,
    ])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    summary_path, out_dir, setup = sys.argv[1:4]
    with open(summary_path, encoding="utf-8") as f:
        s = json.load(f)
    if len(sys.argv) > 4:
        s["halo_dim"] = int(sys.argv[4])
    os.makedirs(out_dir, exist_ok=True)
    rows = s["strategies"]
    ideal = next(iter(rows.values()))["span_ideal"] / 1e3
    box_figure(s, os.path.join(out_dir, "partition_step_memory_box.png"), setup)
    scatter_figure(
        s, os.path.join(out_dir, "partition_balance_vs_time.png"), setup,
        "span", "Span alone doesn't predict training time",
        "Span from the cost model vs measured training step on main. "
        "Lower left is better.",
        r"$\mathit{span}$ from the cost model (thousand edge updates per "
        f"step; perfect balance: {ideal:.1f})",
    )
    scatter_figure(
        s, os.path.join(out_dir, "partition_halo_vs_time.png"), setup,
        "traffic", "Halo traffic alone doesn't predict training time",
        "Halo traffic of the busiest GPU vs measured training step on main. "
        "Lower left is better.",
        "Halo traffic of the busiest GPU (MB per step per sample, fp32, "
        "log scale)",
        log=True,
        note="Halo: cost-model node copies × exchanged feature width × 4 bytes.",
    )
    if s.get("fit"):
        model_figure(s, os.path.join(out_dir, "step_model_fit.png"), setup)


if __name__ == "__main__":
    main()
