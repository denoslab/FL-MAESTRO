"""Paired statistical tests for multi-seed best-accuracy deltas.

Used in §V-B and §V-D to back the "sign-consistent multi-seed lead"
claim with an actual test rather than just per-seed deltas vs. SD.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """One-sided paired t-test for H0: mean(a-b) <= 0 vs H1: mean(a-b) > 0."""
    a, b = np.asarray(a), np.asarray(b)
    diffs = a - b
    n = len(diffs)
    if n < 2:
        return {"t": float("nan"), "p_one_sided": float("nan"), "n": n}
    t, p_two = stats.ttest_1samp(diffs, popmean=0.0)
    p_one = p_two / 2 if t > 0 else 1 - p_two / 2
    return {"t": float(t), "p_one_sided": float(p_one), "n": int(n),
            "mean_diff": float(diffs.mean()), "sd_diff": float(diffs.std(ddof=1))}


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> dict:
    """Wilcoxon signed-rank with explicit min-p-at-N annotation for small N."""
    a, b = np.asarray(a), np.asarray(b)
    diffs = a - b
    n = len(diffs)
    # Smallest two-sided p achievable: 2 / 2^n for the all-positive case
    min_p = 2.0 / (2 ** n)
    if n < 6:
        return {"W": float("nan"), "p_two_sided": float("nan"),
                "min_p_at_n": float(min_p), "n": int(n),
                "note": f"N={n} too small for Wilcoxon to reject at alpha=0.05"}
    w, p = stats.wilcoxon(diffs)
    return {"W": float(w), "p_two_sided": float(p),
            "min_p_at_n": float(min_p), "n": int(n)}


def bootstrap_ci_diff(a: Sequence[float], b: Sequence[float],
                      n_bootstrap: int = 10_000, seed: int = 0,
                      ci: float = 0.95) -> dict:
    """Bootstrap CI on mean(a-b)."""
    a, b = np.asarray(a), np.asarray(b)
    diffs = a - b
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boots = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boots[i] = diffs[idx].mean()
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"lo": float(lo), "hi": float(hi), "n": int(n),
            "n_bootstrap": int(n_bootstrap), "ci": float(ci)}


def main() -> None:
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, nargs="+",
                        default=[Path("results")],
                        help="One or more directories holding *_summary.json files")
    parser.add_argument("--scenario", choices=["hard", "extreme"], default="extreme")
    parser.add_argument("--strategies", nargs=2,
                        default=["JointFL-Coupled", "JointFL-Single"])
    args = parser.parse_args()

    seeds_seen: dict[str, dict[int, float]] = {s: {} for s in args.strategies}
    for rdir in args.results_dir:
        for f in sorted(rdir.glob(f"*_{args.scenario}_*_summary.json")):
            data = json.loads(f.read_text())
            strat = data["strategy"]
            if strat in seeds_seen:
                seed = int(data["seed"])
                if seed not in seeds_seen[strat]:  # first occurrence wins
                    seeds_seen[strat][seed] = float(data["final_accuracy"])

    # Sort by seed and check alignment
    a_seeds = seeds_seen[args.strategies[0]]
    b_seeds = seeds_seen[args.strategies[1]]
    common = sorted(set(a_seeds) & set(b_seeds))
    if len(common) < 2:
        print(f"ERROR: only {len(common)} aligned seed(s) for "
              f"{args.strategies} on {args.scenario}", file=sys.stderr)
        sys.exit(1)
    a = [a_seeds[s] for s in common]
    b = [b_seeds[s] for s in common]
    print(f"# {args.strategies[0]} vs {args.strategies[1]} on {args.scenario}")
    print(f"# Seeds: {common}")
    print(f"# {args.strategies[0]}: {a}")
    print(f"# {args.strategies[1]}: {b}")
    print(f"paired_t_test    = {paired_t_test(a, b)}")
    print(f"wilcoxon         = {wilcoxon_signed_rank(a, b)}")
    print(f"bootstrap_ci_95  = {bootstrap_ci_diff(a, b)}")


if __name__ == "__main__":
    main()
