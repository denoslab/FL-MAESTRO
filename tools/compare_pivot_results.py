#!/usr/bin/env python
"""tools/compare_pivot_results.py

Read all *_summary.json files from a pivot experiment output directory
and print per-scenario comparison tables on the key pivot metrics.

Usage:
    conda run -n ml python tools/compare_pivot_results.py results/pivot_2026-04-10
    conda run -n ml python tools/compare_pivot_results.py results/pivot_run --markdown > report.md
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path


KEY_METRICS = [
    "final_accuracy",
    "total_energy",
    "total_wasted_energy",
    "total_failed_clients",
    "failure_rate",
    "total_comm_bytes",
    "rounds_to_target",
    "best_accuracy",
    "best_round",
    "early_stopped",
    "stopped_at_round",
]


def load_summaries(output_dir: Path) -> list[dict]:
    """Read every *_summary.json in output_dir. Tolerates individual file
    read failures — prints a WARN to stderr and continues."""
    summaries = []
    for path in sorted(output_dir.glob("*_summary.json")):
        try:
            with open(path) as f:
                data = json.load(f)
            data["_file"] = path.name
            summaries.append(data)
        except Exception as e:
            print(f"WARN: failed to read {path}: {e}", file=sys.stderr)
    return summaries


def format_value(value) -> str:
    """Format a metric value for tabular display. Handles None, floats,
    large numbers (scientific notation), and ints/strings."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 1e6 else f"{value:.3e}"
    return str(value)


def print_scenario_table(scenario: str, rows: list[dict], use_markdown: bool) -> None:
    """Print a per-scenario comparison table. Rows are sorted by strategy
    name for deterministic output."""
    rows = sorted(rows, key=lambda r: r.get("strategy", ""))
    if not rows:
        return

    print()
    if use_markdown:
        print(f"## Scenario: {scenario}")
    else:
        print(f"=== Scenario: {scenario} ===")
    print()

    headers = ["strategy", "seed"] + KEY_METRICS
    col_widths = {h: len(h) for h in headers}
    formatted_rows = []
    for r in rows:
        fr = {
            "strategy": str(r.get("strategy", "?")),
            "seed": str(r.get("seed", "?")),
        }
        for m in KEY_METRICS:
            fr[m] = format_value(r.get(m))
        formatted_rows.append(fr)
        for h in headers:
            col_widths[h] = max(col_widths[h], len(fr[h]))

    if use_markdown:
        print("| " + " | ".join(h.ljust(col_widths[h]) for h in headers) + " |")
        print("| " + " | ".join("-" * col_widths[h] for h in headers) + " |")
        for fr in formatted_rows:
            print("| " + " | ".join(fr[h].ljust(col_widths[h]) for h in headers) + " |")
    else:
        header_line = "  ".join(h.ljust(col_widths[h]) for h in headers)
        print(header_line)
        print("-" * len(header_line))
        for fr in formatted_rows:
            print("  ".join(fr[h].ljust(col_widths[h]) for h in headers))


def main():
    parser = argparse.ArgumentParser(
        description="Compare pivot experiment summaries per scenario."
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="Directory containing *_summary.json files",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Emit markdown tables instead of plain text",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        print(f"ERROR: {output_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    summaries = load_summaries(output_dir)
    if not summaries:
        print(f"No *_summary.json files found in {output_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(summaries)} summaries from {output_dir}")

    by_scenario: dict[str, list[dict]] = {}
    for s in summaries:
        by_scenario.setdefault(s.get("scenario", "unknown"), []).append(s)

    for scenario in sorted(by_scenario.keys()):
        print_scenario_table(scenario, by_scenario[scenario], args.markdown)


if __name__ == "__main__":
    main()
