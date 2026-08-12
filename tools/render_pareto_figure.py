"""Scatter plot of (wasted energy %, best accuracy) for all strategies
on extreme. Visualizes the FLM-Coupled / FLM-Independent / FedAvg gap.

Reads *_summary.json files produced by run_experiment.py.

Usage:
    python tools/render_pareto_figure.py --results-dir results --out figures/pareto_frontier.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt


def collect(results_dirs: list[Path], scenario: str) -> dict[str, list[tuple[float, float]]]:
    """Return {strategy: [(waste_pct, best_acc), ...]} across all seeds in
    all dirs. The `final_accuracy` field doubles as best_acc in our codebase."""
    out: dict[str, list[tuple[float, float]]] = {}
    seen: set[tuple[str, str]] = set()  # (strategy, filepath) dedup
    for d in results_dirs:
        for f in sorted(d.glob(f"*_{scenario}_*_summary.json")):
            data = json.loads(f.read_text())
            strat = data["strategy"]
            key = (strat, str(data.get("seed", f.name)))
            if key in seen:
                continue
            seen.add(key)
            energy = data.get("total_energy", 0.0)
            wasted = data.get("total_wasted_energy", 0.0)
            pct = (wasted / energy * 100) if energy else 0.0
            acc = data.get("final_accuracy", data.get("best_accuracy", float("nan")))
            out.setdefault(strat, []).append((pct, acc))
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, nargs="+",
                        default=[Path("results")],
                        help="One or more directories holding *_summary.json files")
    parser.add_argument("--scenario", default="extreme")
    parser.add_argument("--out", type=Path,
                        default=Path("figures/pareto_frontier.pdf"))
    args = parser.parse_args()

    results = collect(args.results_dir, scenario=args.scenario)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))

    flm_primary = {
        "JointFL-Single": ("o", "tab:blue"),
        "JointFL-Independent": ("s", "tab:green"),
        "JointFL-Coupled": ("D", "tab:red"),
    }
    flm_variants_skip = {"JointFL-Coupled+A", "JointFL-Coupled+B", "JointFL-Coupled++"}

    other_label_used = False
    for strat, points in sorted(results.items()):
        if not points or strat in flm_variants_skip:
            continue
        xs, ys = zip(*points)
        if strat in flm_primary:
            marker, color = flm_primary[strat]
            label = strat.replace("JointFL-", "FLM-")
            ax.scatter(xs, ys, label=label, marker=marker, color=color,
                       s=42, alpha=0.85, edgecolors="black", linewidths=0.4)
        else:
            label = "Other baselines" if not other_label_used else None
            other_label_used = True
            ax.scatter(xs, ys, label=label, marker="x", color="gray",
                       s=42, alpha=0.85)

    ax.set_xlabel("Wasted energy")
    ax.set_ylabel("Best test accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
