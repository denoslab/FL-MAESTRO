"""Tabulate orchestration overhead (analysis rounds, messages, token cost,
wall-clock) for FL-MAESTRO variants from results/ JSON files.

Used to populate Table V's overhead columns (Reviewer 3 M6 / Reviewer 4 M2).
"""
from __future__ import annotations

import json
from pathlib import Path

# GPT-4.1-mini pricing (verify in OpenAI pricing page before camera-ready)
PRICE_INPUT_PER_M = 0.40   # USD per 1M input tokens
PRICE_OUTPUT_PER_M = 1.60  # USD per 1M output tokens


def summarize_overhead(results_dir: Path, scenario: str) -> list[dict]:
    """For each strategy with summary JSONs in `results_dir` matching `scenario`,
    return a row of {strategy, n_seeds, avg_analysis_rounds_mean,
    total_analysis_messages_mean, num_rounds_mean}."""
    rows: dict[str, list[dict]] = {}
    for f in sorted(results_dir.glob(f"*_{scenario}_*_summary.json")):
        d = json.loads(f.read_text())
        strat = d["strategy"]
        rows.setdefault(strat, []).append(d)

    out: list[dict] = []
    for strat, seeds in sorted(rows.items()):
        if not strat.startswith(("JointFL", "FL-MAESTRO")):
            continue  # only FL-MAESTRO variants have orchestration overhead
        n = len(seeds)
        avg_rounds = sum(s.get("avg_analysis_rounds", 0) for s in seeds) / n
        total_msgs = sum(s.get("total_analysis_messages", 0) for s in seeds) / n
        num_rounds = sum(s.get("num_rounds", 0) for s in seeds) / n
        out.append({
            "strategy": strat,
            "scenario": scenario,
            "n_seeds": n,
            "avg_analysis_rounds": avg_rounds,
            "total_analysis_messages": total_msgs,
            "num_rounds": num_rounds,
            "messages_per_fl_round": total_msgs / max(num_rounds, 1),
        })
    return out


def estimate_token_cost(avg_input_tokens_per_round: float,
                        avg_output_tokens_per_round: float,
                        rounds: int) -> float:
    """USD cost for `rounds` FL rounds at GPT-4.1-mini pricing."""
    in_cost = avg_input_tokens_per_round * rounds * PRICE_INPUT_PER_M / 1_000_000
    out_cost = avg_output_tokens_per_round * rounds * PRICE_OUTPUT_PER_M / 1_000_000
    return in_cost + out_cost


def render_latex_row(row: dict, dollar_per_round: float) -> str:
    """Render one row in LaTeX for inclusion in Table V."""
    return (
        f"{row['strategy']} & {row['avg_analysis_rounds']:.2f} & "
        f"{row['messages_per_fl_round']:.2f} & "
        f"\\${dollar_per_round * row['num_rounds']:.2f} \\\\"
    )


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results"),
                        help="Directory holding *_summary.json files")
    parser.add_argument("--scenario", choices=["hard", "extreme"], default="extreme")
    parser.add_argument("--avg-input-tokens", type=float, default=2000.0,
                        help="Estimated input tokens per analysis message")
    parser.add_argument("--avg-output-tokens", type=float, default=400.0,
                        help="Estimated output tokens per analysis message")
    args = parser.parse_args()
    rows = summarize_overhead(args.results_dir, args.scenario)
    print(f"# Orchestration overhead on {args.scenario}")
    print(f"# {'strategy':<25} {'avg_rounds':>10} {'msg/round':>10} {'cost/run':>10}")
    for r in rows:
        msgs_per_run = r["total_analysis_messages"]
        # Each message ≈ one input+output LLM call
        cost_per_run = estimate_token_cost(
            args.avg_input_tokens, args.avg_output_tokens, int(msgs_per_run)
        )
        print(f"# {r['strategy']:<25} {r['avg_analysis_rounds']:>10.2f} "
              f"{r['messages_per_fl_round']:>10.2f} ${cost_per_run:>9.2f}")
    print()
    print("# LaTeX rows (paste into Table V):")
    for r in rows:
        msgs_per_run = r["total_analysis_messages"]
        cost_per_run = estimate_token_cost(
            args.avg_input_tokens, args.avg_output_tokens, int(msgs_per_run)
        )
        print(render_latex_row(r, cost_per_run / max(r["num_rounds"], 1)))


if __name__ == "__main__":
    main()
