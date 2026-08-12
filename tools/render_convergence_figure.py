"""Render best_acc-vs-round convergence curves for FL-MAESTRO variants
plus the strongest classical baseline (ResourceAware) on extreme.

Output: paper/figures/convergence_extreme.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STRATEGIES = [
    ("ResourceAware", "tab:gray", "-"),
    ("JointFL-Single", "tab:blue", "--"),
    ("JointFL-Independent", "tab:green", "-."),
    ("JointFL-Coupled", "tab:red", "-"),
]


def load_per_round(results_dir: Path, strategy: str, scenario: str) -> list[list[float]]:
    """Return list of best-accuracy curves (one per seed) for `strategy`."""
    curves: list[list[float]] = []
    for f in sorted(results_dir.glob(f"{strategy}_{scenario}_*_rounds.json")):
        d = json.loads(f.read_text())
        # Schema: list of round dicts with "best_acc", "test_accuracy", or "accuracy"
        if isinstance(d, list):
            accs = [r.get("best_acc", r.get("test_accuracy", r.get("accuracy", float("nan")))) for r in d]
        elif isinstance(d, dict) and "rounds" in d:
            accs = [r.get("best_acc", r.get("test_accuracy", r.get("accuracy", float("nan")))) for r in d["rounds"]]
        else:
            continue
        # Compute running max (best_acc seen so far) if not already
        running = []
        m = -1.0
        for a in accs:
            if a is not None and not (isinstance(a, float) and a != a):  # skip NaN
                m = max(m, a)
            running.append(m if m >= 0 else float("nan"))
        curves.append(running)
    return curves


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results"))
    parser.add_argument("--baseline-results-dir", type=Path,
                        default=Path("results"),
                        help="Where the classical-baseline runs live (may be a separate dir)")
    parser.add_argument("--scenario", default="extreme")
    parser.add_argument("--out", type=Path,
                        default=Path("figures/convergence_extreme.pdf"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for strat, color, ls in STRATEGIES:
        rdir = args.baseline_results_dir if strat == "ResourceAware" else args.results_dir
        curves = load_per_round(rdir, strat, args.scenario)
        if not curves:
            print(f"WARN: no curves for {strat}")
            continue
        # Pad to common length
        max_len = max(len(c) for c in curves)
        padded = np.array([c + [c[-1]] * (max_len - len(c)) for c in curves])
        mean = padded.mean(axis=0)
        std = padded.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
        rounds = np.arange(1, max_len + 1)
        label = strat.replace("JointFL-", "FLM-")
        ax.plot(rounds, mean, label=label,
                color=color, linestyle=ls, linewidth=1.4)
        if len(curves) > 1:
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.15)

    ax.set_xlabel("FL round")
    ax.set_ylabel("Best test accuracy")
    ax.set_title(f"Convergence on {args.scenario} ($\\alpha = 0.1$)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
