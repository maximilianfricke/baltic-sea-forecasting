"""Tables and slide figures from benchmarks/matrix.sbatch results.

    python -m benchmarks.report OUT_DIR STUDY_DIR [STUDY_DIR ...]

Reads every metrics JSON under the study folders (benchmark_results/<study>/
<case>/<job>/), pools the measured steps of all runs of one strategy in one
case, and writes OUT_DIR/results.md plus figures:

    scaling.png     step time against GPU count, one panel per mesh width
    memory.png      peak memory per GPU against mesh width, one line per GPU
                    count, with the 11 GiB limit
    strategies-<case>.png   step-time distribution of every strategy in a case
                    with more than two strategies

Statistic: the median of all measured steps (p20 also in the tables).
"""

# Standard library
import glob
import json
import os
import sys
from collections import defaultdict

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

LIMIT_GIB = 10.9  # usable memory of a GTX 1080 Ti as PyTorch reports it
NAMES = {
    "original": "Original (1 GPU)",
    "rcb": "RCB (old default)",
    "model_bands": "Model-optimised bands",
    "model_refined": "Model-optimised, refined",
    "per_layer_geo_rcb": "Per-layer split (Max)",
    "per_layer_rcb": "Per-layer RCB (Alex)",
    "mesh0_metis_unweighted": "METIS on mesh 0 (Nils)",
}
# Mesh widths: one hue, light to dark (magnitude)
WIDTH_SHADES = {64: "#b9c08a", 128: "#8f9a4c", 192: "#66722c", 256: "#3f4a12"}


def load(study_dirs):
    """{(case, strategy): row} with pooled measured steps."""
    rows = {}
    for study in study_dirs:
        for path in sorted(glob.glob(os.path.join(study, "*", "*", "*.json"))):
            case = path.split(os.sep)[-3]
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            strategy = "original" if d["impl"] == "original" else d["partition"]
            key = (os.path.basename(study), case, strategy)
            row = rows.setdefault(key, {
                "study": key[0], "case": case, "strategy": strategy,
                "gpus": d["ranks"], "width": d["hidden_dim"],
                "res": "0.25°" if "analysis" in d["graph"] else "1°",
                "ar": d["ar_steps_train"], "batch": d["batch_size"],
                "ckpt": d["grad_checkpointing"], "backend": d["halo_backend"],
                "steps": [], "run_medians": [], "peak": 0.0,
            })
            measured = d["step_ms"][d["warmup_steps"]:]
            row["steps"] += measured
            row["run_medians"].append(float(np.median(measured)))
            row["peak"] = max(row["peak"], max(d["peak_gib_per_rank"]))
    for row in rows.values():
        row["median"] = float(np.median(row["steps"]))
        row["p20"] = float(np.percentile(row["steps"], 20))
    return rows


def failed_cases(study_dirs):
    """Cases whose log shows an out-of-memory error: {case: True}."""
    out = {}
    for study in study_dirs:
        for log in glob.glob(os.path.join(study, "*", "*", "*.log")):
            with open(log, encoding="utf-8", errors="replace") as f:
                text = f.read()
            if "OutOfMemoryError" in text or "CUDA out of memory" in text:
                out[log.split(os.sep)[-3]] = True
    return out


def table(rows, oom):
    lines = [
        "| Case | GPUs | Res. | Width | Rollout | Batch | Ckpt | Backend | "
        "Strategy | Median ms | p20 ms | Run medians | Peak GiB |",
        "|" + "---|" * 13,
    ]
    for r in sorted(rows.values(), key=lambda r: (r["study"], r["res"], r["width"], r["gpus"], r["case"], r["median"])):
        lines.append(
            f"| {r['case']} | {r['gpus']} | {r['res']} | {r['width']} | {r['ar']} "
            f"| {r['batch']} | {'on' if r['ckpt'] else 'off'} | {r['backend']} "
            f"| {NAMES.get(r['strategy'], r['strategy'])} | {r['median']:.1f} "
            f"| {r['p20']:.1f} | {', '.join(f'{m:.0f}' for m in r['run_medians'])} "
            f"| {r['peak']:.2f} |"
        )
    if oom:
        lines.append("")
        lines.append("Out of memory: " + ", ".join(sorted(oom)))
    return "\n".join(lines)


def is_reference(r):
    """Default settings (the scaling grid), not a settings variant."""
    return r["ar"] == 1 and r["batch"] == 1 and r["ckpt"] and r["backend"] in ("physicsnemo", None)


def scaling_figure(rows, res, out, setup, oom=()):
    ref = [r for r in rows.values() if is_reference(r) and r["res"] == res]
    widths = sorted({r["width"] for r in ref if r["strategy"] != "original"})
    if not widths:
        return
    has_original = any(r["strategy"] == "original" for r in ref)
    fig = page(f"Step time against GPU count ({res})",
               "Training step, median of all measured steps."
               + (" Dotted: perfect scaling from the original model on one GPU."
                  if has_original else ""))
    n = len(widths)
    legend = {}
    for i, w in enumerate(widths):
        slot = 0.92 / max(n, 2)
        ax = fig.add_axes([0.07 + i * slot, 0.17, slot - 0.045, 0.56])
        series = {
            "rcb": ([], []), "model_bands": ([], []), "model_refined": ([], []),
        }
        for r in ref:
            if r["width"] == w and r["strategy"] in series and r["gpus"] > 1:
                series[r["strategy"]][0].append(r["gpus"])
                series[r["strategy"]][1].append(r["median"])
        orig = [r for r in ref if r["width"] == w and r["strategy"] == "original"]
        top = 0
        if orig:
            t1 = orig[0]["median"]
            g = np.array([1, 2, 3, 4])
            ax.plot(g, t1 / g, ":", color=MUTED, linewidth=1.5)
            ax.plot([1], [t1], "o", color=INK, markersize=8, zorder=3)
            ax.annotate(f"original\n{t1:.0f} ms", (1, t1), xytext=(6, 0),
                        textcoords="offset points", fontsize=11, color=INK,
                        va="center")
            top = t1
        for s, colour, ls in (("rcb", NEUTRAL, "--"), ("model_bands", HIGHLIGHT, "-"),
                              ("model_refined", HIGHLIGHT, ":")):
            x, y = series[s]
            if not x:
                continue
            order = np.argsort(x)
            x, y = np.array(x)[order], np.array(y)[order]
            ax.plot(x, y, ls, color=colour, linewidth=2, marker="o",
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                    label=NAMES[s])
            top = max(top, y.max())
        ax.set_xlim(0.6, 4.4)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(0, top * 1.12 if top else 1)
        ax.set_title(f"mesh width {w}", fontsize=15, color=INK, loc="left")
        # Out of memory: a whole case, or a strategy missing from a case
        notes = []
        prefix = "q" if res == "0.25°" else "w"
        for g in (2, 3, 4):
            if f"{prefix}{w}-{g}gpu" not in oom:
                continue
            ran = {r["strategy"] for r in ref if r["width"] == w and r["gpus"] == g}
            missing = [NAMES[s].split(" (")[0] for s in ("rcb", "model_bands")
                       if s not in ran]
            notes.append(f"{g} GPUs: " + (", ".join(missing) if ran else "all"))
        if f"{prefix}{w}-original" in oom:
            notes.insert(0, "1 GPU")
        if notes:
            ax.text(0.03, 0.03, "out of memory:\n" + "\n".join(notes),
                    transform=ax.transAxes, fontsize=11, color=MUTED,
                    va="bottom")
        ax.grid(axis="y", color=GRID)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=12)
        ax.set_xlabel("GPUs", color=MUTED, fontsize=13)
        if i == 0:
            ax.set_ylabel("ms per training step", color=MUTED, fontsize=13)
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            legend.setdefault(l, h)
    if has_original:
        legend["Perfect scaling"] = plt.Line2D([], [], linestyle=":",
                                               color=MUTED, linewidth=1.5)
    fig.legend(legend.values(), legend.keys(), loc="upper left",
               bbox_to_anchor=(0.065, 0.86), ncol=len(legend), frameon=False,
               fontsize=13)
    footer(fig, ["Missing points: out of memory or not run."
                 + ("" if has_original else " No one-GPU reference: nothing "
                    "fits on one GPU at this resolution."), setup])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def memory_figure(rows, oom, res, out, setup):
    ref = [r for r in rows.values() if is_reference(r) and r["res"] == res
           and r["strategy"] in ("model_bands", "original")]
    if not ref:
        return
    fig = page(f"Largest model per GPU count ({res})",
               "Peak memory per GPU (busiest GPU) against mesh width. Above "
               "the line: out of memory.")
    ax = fig.add_axes([0.09, 0.17, 0.62, 0.64])
    shades = {1: "#1f1f1c", 2: "#7d7d72", 3: "#8f9a4c", 4: HIGHLIGHT}
    for g in sorted({r["gpus"] for r in ref}):
        pts = sorted((r["width"], r["peak"]) for r in ref if r["gpus"] == g)
        x, y = zip(*pts)
        ax.plot(x, y, "-", color=shades.get(g, INK), linewidth=2, marker="o",
                markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{g} GPU{'s' if g > 1 else ''}", (x[-1], y[-1]),
                    xytext=(8, 0), textcoords="offset points", fontsize=13,
                    color=INK, va="center")
    ax.axhline(LIMIT_GIB, color=MUTED, linewidth=1.5, linestyle="--")
    ax.annotate("GTX 1080 Ti limit", (ax.get_xlim()[0], LIMIT_GIB),
                xytext=(4, 4), textcoords="offset points", fontsize=12,
                color=MUTED)
    ax.set_xticks(sorted({r["width"] for r in ref}))
    ax.set_xlabel("Mesh width (grid and mesh nodes: half; grid-mesh edges: an eighth)",
                  color=MUTED, fontsize=13)
    ax.set_ylabel("Peak memory per GPU (GiB)", color=MUTED, fontsize=13)
    ax.set_ylim(0, 12)
    ax.grid(axis="y", color=GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=12)
    lines = []
    rcb = [r for r in rows.values() if is_reference(r) and r["res"] == res
           and r["strategy"] == "rcb"]
    for g in (1, 2, 3, 4):
        fits = [r["width"] for r in ref if r["gpus"] == g]
        if not fits:
            continue
        line = f"{g} GPU{'s' if g > 1 else ''}: width {max(fits)}"
        rcb_fits = [r["width"] for r in rcb if r["gpus"] == g]
        if g > 1 and rcb_fits and max(rcb_fits) < max(fits):
            line += f" (RCB: {max(rcb_fits)})"
        lines.append(line)
    fig.text(0.75, 0.75, "Largest width that trained", fontsize=14, color=MUTED)
    for i, line in enumerate(lines):
        fig.text(0.75, 0.70 - i * 0.05, line, fontsize=14, color=INK)
    footer(fig, ["Out of memory: " + (", ".join(sorted(oom)) or "none"), setup])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def strategies_figure(rows, case, out, setup):
    rs = sorted((r for r in rows.values() if r["case"] == case),
                key=lambda r: r["median"])
    if len(rs) < 3:
        return
    r0 = rs[0]
    fig = page(f"Strategies compared: mesh width {r0['width']}, {r0['res']}, "
               f"{r0['gpus']} GPUs",
               "Training step time, all measured steps of 3 shuffled, "
               "interleaved runs. Lower is better.")
    ax = fig.add_axes([0.25, 0.17, 0.68, 0.64])
    for i, r in enumerate(rs[::-1]):
        c = HIGHLIGHT if r["strategy"].startswith("model_") else NEUTRAL
        ax.boxplot(r["steps"], positions=[i], orientation="horizontal",
                   widths=0.5, whis=1.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=c, edgecolor=c, alpha=0.3, linewidth=0),
                   medianprops=dict(color=c, linewidth=3),
                   whiskerprops=dict(color=c, linewidth=2),
                   capprops=dict(color=c, linewidth=2))
        ax.text(np.percentile(r["steps"], 75), i + 0.36,
                f"  median {r['median']:.1f} ms", fontsize=13, color=INK,
                va="center", weight="bold" if r is rs[0] else "normal")
    ax.set_yticks(range(len(rs)))
    ax.set_yticklabels([NAMES.get(r["strategy"], r["strategy"]) for r in rs[::-1]],
                       fontsize=14)
    ax.set_xlabel("ms per training step", color=MUTED, fontsize=13)
    ax.grid(axis="x", color=GRID)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=MUTED, labelsize=12)
    ax.tick_params(axis="y", left=False)
    for label, r in zip(ax.get_yticklabels(), rs[::-1]):
        model = r["strategy"].startswith("model_")
        label.set_color(HIGHLIGHT if model else INK)
        label.set_fontweight("bold" if model else "normal")
    spread = max(max(r["run_medians"]) / min(r["run_medians"]) - 1 for r in rs)
    footer(fig, ["Box: middle half of the steps; line: median; whiskers: "
                 f"1.5 × IQR. Run medians of one strategy differ by up to "
                 f"{spread:.0%}.", setup])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def gain_figure(rows, out, setup):
    """model_bands' speed-up over RCB in every case that ran both."""
    pairs = []
    for case in {r["case"] for r in rows.values()}:
        rs = {r["strategy"]: r for r in rows.values() if r["case"] == case}
        best = rs.get("model_bands")
        if "rcb" in rs and best:
            r = rs["rcb"]
            label = (f"{r['res']}, width {r['width']}, {r['gpus']} GPUs"
                     + (f", rollout {r['ar']}" if r["ar"] != 1 else "")
                     + (f", batch {r['batch']}" if r["batch"] != 1 else "")
                     + (", no checkpointing" if not r["ckpt"] else "")
                     + (", P2P" if r["backend"] == "p2p" else ""))
            unstable = any(max(x["run_medians"]) > 1.05 * min(x["run_medians"])
                           for x in (r, best))
            pairs.append((label + (" *" if unstable else ""),
                          rs["rcb"]["median"] / best["median"] - 1,
                          rs["rcb"]["median"], best["median"]))
    if not pairs:
        return
    pairs.sort(key=lambda p: p[1])
    fig = page("Model-optimised bands against RCB, every configuration",
               "Speed-up of the training step over the old default (median "
               "step times). Right of zero: model_bands is faster.")
    ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])
    y = np.arange(len(pairs))
    gains = [100 * p[1] for p in pairs]
    ax.barh(y, gains, height=0.6,
            color=[HIGHLIGHT if g > 0 else NEUTRAL for g in gains])
    for yi, (label, g, t_rcb, t_mb) in zip(y, pairs):
        ax.text(max(100 * g, 0) + 0.4, yi, f"{100 * g:+.0f}%  ({t_rcb:.0f} → {t_mb:.0f} ms)",
                va="center", fontsize=11, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in pairs], fontsize=12, color=INK)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel("Speed-up over RCB (%)", color=MUTED, fontsize=13)
    ax.set_xlim(min(0, min(gains)) - 2, max(gains) + 12)
    ax.grid(axis="x", color=GRID)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=MUTED, labelsize=12)
    ax.tick_params(axis="y", left=False)
    footer(fig, ["Each bar: RCB and model_bands timed in the same job, 3 "
                 "shuffled, interleaved runs each. *: runs of one strategy "
                 "differ by more than 5%.",
                 "Unless the label says otherwise: " + setup[0].lower() + setup[1:]])
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    out_dir, *studies = sys.argv[1:]
    os.makedirs(out_dir, exist_ok=True)
    rows = load(studies)
    oom = failed_cases(studies)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write("# Benchmark results\n\nStudies: " + ", ".join(studies) + "\n\n")
        f.write(table(rows, oom) + "\n")
    setup = ("Paper's layers (6/1/1) and width ratios, 4× GTX 1080 Ti node, fp32, "
             "batch 1, 1-step rollout, checkpointing, PhysicsNeMo halo exchange")
    for res, tag in (("1°", "1deg"), ("0.25°", "025")):
        scaling_figure(rows, res, os.path.join(out_dir, f"scaling-{tag}.png"),
                       setup, oom)
        memory_figure(rows, {c for c in oom if (c.startswith("q") == (tag == "025"))},
                      res, os.path.join(out_dir, f"memory-{tag}.png"), setup)
    gain_figure(rows, os.path.join(out_dir, "gain-over-rcb.png"), setup)
    for case in sorted({r["case"] for r in rows.values()}):
        strategies_figure(rows, case, os.path.join(out_dir, f"strategies-{case}.png"), setup)


if __name__ == "__main__":
    main()
