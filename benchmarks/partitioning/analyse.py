"""Summarise main-branch partition benchmarks and fit the step-time model.

Reads the metrics JSON files written by ``graph_parallel_run --metrics-json``
(and the owners saved next to them), computes span and halo traffic of every
partition with the graph-viewer cost model, and fits

    time = constant + a * span + b * traffic

Usage:
    python -m benchmarks.partitioning.analyse RESULTS_DIR [RESULTS_DIR ...]
        --tag h256-4gpu-physicsnemo-global_hierarchical_graph
        --config sample_data/global_ocean_1.yaml --cost COST.json
        [--out summary.json]
"""

# Standard library
import argparse
import glob
import json
import os
from collections import defaultdict

# Third-party
import numpy as np

# First-party
from neural_lam.graph_viewer.costs import CostModel
from neural_lam.graph_viewer.graph import load_viewer_graph
from neural_lam.graph_viewer.partition import load_owner_file
from neural_lam.graph_viewer.step_model import step_terms

NAMES = {
    "rcb": "RCB (main's default)",
    "rcb_cost": "RCB, cost-balanced",
    "lon_bands": "Longitude bands",
    "lon_bands_cost": "Longitude bands, cost-balanced",
    "per_layer_geo_rcb": "Per-layer split",
    "chunks": "Node-ID chunks",
    "mesh0_rcb": "RCB on G0",
    "mesh0_rcb_unweighted": "RCB on G0, unweighted",
    "mesh0_metis": "METIS on G0",
    "mesh0_mtkahypar": "Mt-KaHyPar on G0",
    "model_bands": "Model-optimised bands",
    "model_refined": "Model-optimised, refined",
    "syn_noise01": "synthetic: noise 1%",
    "syn_noise03": "synthetic: noise 3%",
    "syn_noise10": "synthetic: noise 10%",
    "syn_noise30": "synthetic: noise 30%",
    "syn_skew10": "synthetic: skew 10%",
    "syn_skew20": "synthetic: skew 20%",
    "syn_skew10_noise03": "synthetic: skew 10% + noise 3%",
}
VARIANTS = {"fit025": "0.25° coefficients", "fit1": "1° main coefficients"}


def display_name(key):
    name, _, variant = key.partition("+")
    base = NAMES.get(name, name)
    return f"{base} ({VARIANTS.get(variant, variant)})" if variant else base


def load_runs(dirs, tag):
    """{strategy: [run record, ...]} for completed runs with ``tag``."""
    runs = defaultdict(list)
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, f"{tag}-*-rep*.json"))):
            strategy = os.path.basename(path)[len(tag) + 1:].rsplit("-rep", 1)[0]
            with open(path, encoding="utf-8") as f:
                record = json.load(f)
            record["path"] = path
            record["job"] = os.path.basename(os.path.dirname(path))
            runs[strategy].append(record)
    return dict(runs)


STATISTICS = {
    "mean": np.mean,
    "median": np.median,
    "p20": lambda x: np.percentile(x, 20),  # robust to bursts of interference
}


def summarise(runs, graph, model, stat="mean"):
    rows = {}
    for strategy, records in runs.items():
        k = records[0]["ranks"]
        steps = np.concatenate(
            [r["step_ms"][r["warmup_steps"]:] for r in records]
        )
        owners, _ = load_owner_file(records[0]["path"] + ".owners.npz", graph)
        for r in records[1:]:  # every repetition must use the same split
            other, _ = load_owner_file(r["path"] + ".owners.npz", graph)
            if any((a != b).any() for a, b in zip(owners, other)):
                print(f"warning: {strategy} owners differ between runs")
        terms = step_terms(graph, owners, k, model)
        rows[strategy] = {
            "name": display_name(strategy),
            "runs": len(records),
            "steps": int(len(steps)),
            "time_ms": float(STATISTICS[stat](steps)),
            "mean_ms": float(steps.mean()),
            "median_ms": float(np.median(steps)),
            "run_means_ms": [float(np.mean(r["step_ms"][r["warmup_steps"]:]))
                             for r in records],
            "peak_gib": float(np.mean([max(r["peak_gib_per_rank"]) for r in records])),
            "span": terms.span,
            "span_ideal": terms.span_ideal,
            "traffic": terms.traffic,
            "predicted_ms": terms.time_ms,
            "jobs": sorted({r["job"] for r in records}),
            "step_ms": steps.tolist(),
        }
    return rows


def fit(rows, keys=None):
    """Least squares time = c + a span + b traffic; returns coefficients,
    R² and RMS error."""
    keys = list(rows) if keys is None else keys
    X = np.array([[1.0, rows[k]["span"], rows[k]["traffic"]] for k in keys])
    y = np.array([rows[k]["time_ms"] for k in keys])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef
    r2 = 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))
    return {
        "constant_ms": float(coef[0]),
        "span_us": float(coef[1] * 1e3),
        "traffic_us": float(coef[2] * 1e3),
        "r2": float(r2),
        "rms_ms": float(np.sqrt(np.mean(residual**2))),
        "strategies": keys,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--config", default="sample_data/global_ocean_1.yaml")
    parser.add_argument("--graph")
    parser.add_argument(
        "--cost",
        default="neural_lam/graph_viewer/weights/global_hierarchical_graph_h256.json",
    )
    parser.add_argument("--out")
    parser.add_argument("--stat", choices=list(STATISTICS), default="mean")
    parser.add_argument(
        "--write-cost", metavar="JSON",
        help="Save the cost model with the fit as its step_time section",
    )
    args = parser.parse_args()
    runs = load_runs(args.dirs, args.tag)
    if not runs:
        raise SystemExit(f"no runs with tag {args.tag}")
    graph_name = args.graph or next(iter(runs.values()))[0]["graph"]
    graph = load_viewer_graph(args.config, graph_name)
    model = CostModel.load(args.cost)
    rows = summarise(runs, graph, model, args.stat)
    coefficients = fit(rows) if len(rows) >= 4 else None
    print(f"{'strategy':32s} runs  time   median  peak   span    traffic  old-model  new-model")
    print(f"time: {args.stat} of all measured steps")
    for key in sorted(rows, key=lambda k: rows[k]["time_ms"]):
        r = rows[key]
        new = (
            coefficients["constant_ms"]
            + coefficients["span_us"] * 1e-3 * r["span"]
            + coefficients["traffic_us"] * 1e-3 * r["traffic"]
            if coefficients
            else float("nan")
        )
        spread = np.ptp(r["run_means_ms"])
        print(
            f"{r['name']:32s} {r['runs']:3d} {r['time_ms']:7.1f} {r['median_ms']:7.1f} "
            f"{r['peak_gib']:5.2f} {r['span'] / 1e3:7.1f} {r['traffic']:8.0f} "
            f"{r['predicted_ms']:8.1f} {new:9.1f}   (run spread {spread:.1f})"
        )
    if coefficients:
        print(
            "fit: time = {constant_ms:.1f} ms + {span_us:.3f} us x span + "
            "{traffic_us:.3f} us x traffic, R2 {r2:.3f}, RMS {rms_ms:.2f} ms".format(
                **coefficients
            )
        )
    if args.write_cost and coefficients:
        model.step_time = {
            "constant_ms": coefficients["constant_ms"],
            "span_us": coefficients["span_us"],
            "traffic_us": coefficients["traffic_us"],
            "source": f"fit on {len(rows)} partitions ({args.tag}, jobs "
            f"{', '.join(sorted({j for r in rows.values() for j in r['jobs']}))}),"
            f" R2 {coefficients['r2']:.3f}",
        }
        model.save(args.write_cost)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {"tag": args.tag, "graph": graph_name, "cost_model": args.cost,
                 "stat": args.stat,
                 "hidden_dim": next(iter(runs.values()))[0]["hidden_dim"],
                 "fit": coefficients, "strategies": rows},
                f, indent=1,
            )


if __name__ == "__main__":
    main()
