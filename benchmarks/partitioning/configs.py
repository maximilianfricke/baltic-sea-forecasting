"""Compare strategies across configurations (several ``analyse.py``
summaries): a markdown table and a slide of step time relative to main's
default strategy.

    python -m benchmarks.partitioning.configs OUT.png OUT.md LABEL=SUMMARY.json ...
"""

# Standard library
import json
import sys

# Third-party
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# First-party
from benchmarks.partitioning.figures import (  # noqa: E402
    GRID,
    HIGHLIGHT,
    INK,
    MUTED,
    NEUTRAL,
    footer,
    page,
)

REFERENCE = "rcb"


def main():
    out_png, out_md, *specs = sys.argv[1:]
    configs = []
    for spec in specs:
        label, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            configs.append((label, json.load(f)))
    keys = []
    for _, s in configs:
        # Synthetic partitions only serve the model fit
        keys += [k for k in s["strategies"] if k not in keys and not k.startswith("syn_")]
    names = {k: s["strategies"][k]["name"] for _, s in configs for k in s["strategies"]}

    def relative(s, k):
        rows = s["strategies"]
        if k not in rows or REFERENCE not in rows:
            return None
        return 100 * (rows[k]["time_ms"] / rows[REFERENCE]["time_ms"] - 1)

    # Order strategies by their mean relative time over configurations
    def score(k):
        v = [relative(s, k) for _, s in configs if relative(s, k) is not None]
        return np.mean(v) if v else np.inf

    keys.sort(key=score)

    lines = ["| Strategy | " + " | ".join(label for label, _ in configs) + " |",
             "| --- |" + " ---: |" * len(configs)]
    for k in keys:
        cells = []
        for _, s in configs:
            rows = s["strategies"]
            if k in rows:
                r = relative(s, k)
                cells.append(f"{rows[k]['time_ms']:.1f} ({r:+.1f}%)" if r is not None
                             else f"{rows[k]['time_ms']:.1f}")
            else:
                cells.append("—")
        lines.append(f"| {names[k]} | " + " | ".join(cells) + " |")
    fits = ["", "| Fit | " + " | ".join(label for label, _ in configs) + " |",
            "| --- |" + " ---: |" * len(configs)]
    for field, fmt in (("constant_ms", "{:.1f} ms"), ("span_us", "{:.3f} µs"),
                       ("traffic_us", "{:.3f} µs"), ("r2", "{:.3f}"), ("rms_ms", "{:.2f} ms")):
        fits.append(f"| {field} | " + " | ".join(
            fmt.format(s["fit"][field]) if s.get("fit") else "—" for _, s in configs) + " |")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("Mean step time in ms (relative to main's default, RCB).\n\n")
        f.write("\n".join(lines + fits) + "\n")
    print("\n".join(lines + fits))

    fig = page("Model-optimised bands beat main's default everywhere",
               "Mean step time relative to main's default (RCB); left is better. "
               "At hidden 64 all strategies are within noise.")
    ax = fig.add_axes([0.25, 0.17, 0.72, 0.64])
    n = len(configs)
    offsets = np.linspace(-0.3, 0.3, n) if n > 1 else [0.0]
    markers = ["o", "s", "D", "^", "v", "P", "X"]
    y = np.arange(len(keys))[::-1]
    for (label, s), dy, marker in zip(configs, offsets, markers):
        xs, ys, cs = [], [], []
        for k, yk in zip(keys, y):
            r = relative(s, k)
            if r is None:
                continue
            xs.append(r)
            ys.append(yk + dy)
            cs.append(HIGHLIGHT if k.startswith("model_") else NEUTRAL)
        ax.scatter(xs, ys, s=70, c=cs, marker=marker, edgecolors="white",
                   linewidths=1, zorder=3, label=label)
    ax.axvline(0, color=MUTED, linewidth=1.2, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([names[k] for k in keys], fontsize=15)
    for t, k in zip(ax.get_yticklabels(), keys):
        t.set_color(HIGHLIGHT if k.startswith("model_") else INK)
        if k.startswith("model_"):
            t.set_weight("bold")
    ax.set_xlabel("Step time relative to RCB, main's default (%)", color=MUTED,
                  fontsize=15)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=13)
    ax.tick_params(axis="y", length=0)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=13,
                       title="configuration", title_fontsize=13)
    for handle in legend.legend_handles:
        handle.set_facecolor(NEUTRAL)
    footer(fig, [
        "Each marker: mean of all measured steps over 2–4 interleaved runs in one Slurm job "
        "(0.25°: 20th percentile, as the node had bursts of interference).",
        "Main branch, GTX 1080 Ti, batch 2 (0.25°: batch 1), one AR step. Configurations "
        "differ in graph, hidden size, GPU count or halo backend.",
    ])
    fig.savefig(out_png, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
