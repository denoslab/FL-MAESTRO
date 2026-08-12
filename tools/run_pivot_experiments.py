#!/usr/bin/env python
"""tools/run_pivot_experiments.py

Post-pivot experiment suite runner. Runs baselines and (optionally) agent
variants sequentially, writing one JSON pair per (strategy x scenario x seed)
combo to a timestamped output directory. Designed to be launched once and
left to run overnight.

Usage (background, recommended):
    mkdir -p results/pivot_$(date +%Y-%m-%d)
    nohup conda run -n ml python -u tools/run_pivot_experiments.py \
        --output results/pivot_$(date +%Y-%m-%d) > run.log 2>&1 &
    tail -f run.log     # watch progress

Usage (foreground):
    conda run -n ml python -u tools/run_pivot_experiments.py --output results/pivot_test
"""
from __future__ import annotations
import argparse
import copy
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, ".")


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(str(log_path)),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return logging.getLogger("pivot-runner")


def build_baseline_strategies():
    """Construct factories for all baselines. Cheap — no API calls."""
    from src.baselines.fedavg import FedAvg
    from src.baselines.topology_best import TopologyBestFixed
    from src.baselines.resource_aware import ResourceAware
    from src.baselines.pipeline import PipelineIndependent
    from src.baselines.rule_based import RuleBasedJoint
    from src.agent.schemas import TopologyType
    return [
        ("FedAvg", lambda: FedAvg()),
        ("TopologyBestFixed", lambda: TopologyBestFixed(topology=TopologyType.HIERARCHICAL)),
        ("ResourceAware", lambda: ResourceAware()),
        ("PipelineIndependent", lambda: PipelineIndependent()),
        ("RuleBasedJoint", lambda: RuleBasedJoint()),
    ]


def build_agent_strategies(backend_config=None):
    """Construct factories for the agent variants (baseline coupled, +A, +B, ++).

    With backend_config=None (default), strategies use OpenAI GPT-4.1-mini —
    OPENAI_API_KEY is required. With a ModelBackendConfig, strategies route
    through vLLM / Ollama / other CAMEL-supported platform, and no OpenAI
    key is required.
    """
    from src.agent.coordinator import (
        JointFLSingle, JointFLIndependent, JointFLCoupled, JointFLCoupledPlusPlus,
    )
    kwargs = {"backend_config": backend_config} if backend_config else {}
    return [
        ("JointFL-Single", lambda: JointFLSingle(**kwargs)),
        ("JointFL-Independent", lambda: JointFLIndependent(**kwargs)),
        ("JointFL-Coupled", lambda: JointFLCoupled(max_analysis_rounds=3, **kwargs)),
        ("JointFL-Coupled+A", lambda: JointFLCoupledPlusPlus(
            multithreshold_enabled=True, negotiation_enabled=False, **kwargs)),
        ("JointFL-Coupled+B", lambda: JointFLCoupledPlusPlus(
            multithreshold_enabled=False, negotiation_enabled=True, **kwargs)),
        ("JointFL-Coupled++", lambda: JointFLCoupledPlusPlus(**kwargs)),
    ]


def load_api_key_if_present():
    """Load OPENAI_API_KEY from .api_keys.json if the env var is not set.
    Returns True if an API key is now available, False otherwise."""
    if os.environ.get("OPENAI_API_KEY"):
        return True
    api_keys_path = Path(".api_keys.json")
    if api_keys_path.exists():
        try:
            with open(api_keys_path) as f:
                keys = json.load(f)
            if "OPENAI_API_KEY" in keys:
                os.environ["OPENAI_API_KEY"] = keys["OPENAI_API_KEY"]
                return True
        except Exception:
            pass
    return False


def run_one(
    strategy_name,
    strategy_factory,
    scenario_name,
    seed,
    num_rounds,
    output_dir,
    logger,
    patience: int = 3,
    min_delta: float = 0.001,
    early_stopping_enabled: bool = True,
):
    """Run a single (strategy, scenario, seed) combo. The underlying
    run_experiment() writes {strategy}_{scenario}_seed{seed}_{summary,rounds}.json
    into output_dir automatically — we only log timing and key metrics here.

    Returns True on success, False on failure. Never raises — failures are
    logged and the caller continues to the next combo.
    """
    from src.experiment.scenarios import get_scenario
    from src.experiment.runner import run_experiment

    t0 = time.time()
    logger.info(
        f"START {strategy_name:<20} x {scenario_name:<8} x seed={seed} x rounds={num_rounds}"
    )
    try:
        scenario = copy.deepcopy(get_scenario(scenario_name))
        scenario.num_rounds = num_rounds
        scenario.patience = patience
        scenario.min_delta = min_delta
        scenario.early_stopping_enabled = early_stopping_enabled
        strategy = strategy_factory()
        metrics = run_experiment(strategy, scenario, seed=seed, output_dir=str(output_dir))
        dt = time.time() - t0
        summary = metrics.summary()

        # +1 converts 0-indexed round_idx to 1-indexed round number to match
        # the "Round N/M" convention in runner.py progress logs. The JSON
        # field (summary['stopped_at_round']) stays 0-indexed for
        # programmatic consumers like tools/compare_pivot_results.py.
        # Leading space is intentional — joins cleanly with the preceding
        # token in the log line so empty stop_str doesn't leave double
        # spaces.
        stop_str = (
            f" stopped@{summary['stopped_at_round'] + 1}"
            if summary.get("early_stopped")
            else ""
        )
        # best_accuracy is non-None in practice because main()'s argparse
        # guards reject num_rounds<1, so the round loop always runs ≥1
        # iteration and Task 4's wiring populates the field. But run_one()
        # is a reusable top-level helper — a direct caller that bypasses
        # argparse could pass num_rounds=0 and get best_accuracy=None. The
        # N/A fallback prevents the format string from raising TypeError
        # (which would be caught by the broad except below and silently
        # mislabel a successful experiment as FAIL).
        best_acc_str = (
            f"{summary['best_accuracy']:.4f}"
            if summary.get("best_accuracy") is not None
            else "N/A"
        )
        logger.info(
            f"DONE  {strategy_name:<20} x {scenario_name:<8} x seed={seed} "
            f"in {dt:.0f}s -- acc={summary['final_accuracy']:.4f} "
            f"best_acc={best_acc_str}{stop_str} "
            f"wasted={summary['total_wasted_energy']:.4f} "
            f"failed={summary['total_failed_clients']} "
            f"failure_rate={summary['failure_rate']:.4f}"
        )
        return True
    except Exception as e:
        dt = time.time() - t0
        logger.error(
            f"FAIL  {strategy_name:<20} x {scenario_name:<8} x seed={seed} "
            f"after {dt:.0f}s: {type(e).__name__}: {e}"
        )
        logger.error(traceback.format_exc())
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run the post-pivot experiment suite sequentially.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=str, default="results/pivot_run",
                        help="Output directory for per-combo JSONs and run.log")
    parser.add_argument("--baseline-rounds", type=int, default=15,
                        help="FL rounds per baseline run (default 15)")
    parser.add_argument("--agent-rounds", type=int, default=10,
                        help="FL rounds per agent run (default 10)")
    parser.add_argument("--baseline-scenarios", nargs="+",
                        default=["easy", "medium", "hard"],
                        help="Scenarios to run baselines on")
    parser.add_argument("--agent-scenarios", nargs="+",
                        default=["medium", "hard"],
                        help="Scenarios to run agent variants on")
    parser.add_argument("--baseline-seeds", type=int, nargs="+", default=[42],
                        help="Seeds for baseline runs")
    parser.add_argument("--agent-seeds", type=int, nargs="+", default=[42],
                        help="Seeds for agent runs")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Skip the baseline phase")
    parser.add_argument("--skip-agents", action="store_true",
                        help="Skip the agent phase even if an API key is present")
    parser.add_argument("--patience", type=int, default=3,
                        help="Early-stopping patience: stop after N consecutive rounds "
                             "without strict accuracy improvement (default 3)")
    parser.add_argument("--min-delta", type=float, default=0.001,
                        help="Early-stopping min delta: improvement must exceed "
                             "best_acc + min_delta to reset the patience counter (default 0.001)")
    parser.add_argument("--disable-early-stopping", action="store_true",
                        help="Disable early stopping entirely; every combo runs the full "
                             "--baseline-rounds / --agent-rounds budget")
    parser.add_argument("--model-backend", type=str, default="openai",
                        choices=[
                            "openai",
                            "local-qwen", "local-mistral", "local-llama",
                            "ollama-gemma4-e4b", "ollama-qwen3-122b-moe",
                            "ollama-qwen3-35b",
                        ],
                        help="LLM backend for agent strategies (default openai). "
                             "Only affects --agents phase. Baselines always run locally.")
    parser.add_argument("--vllm-url", type=str, default="http://localhost:8000/v1",
                        help="vLLM server URL (only used with local-* backends)")
    parser.add_argument("--ollama-url", type=str,
                        default=os.environ.get("OLLAMA_BASE_URL",
                                               "http://localhost:11434/v1"),
                        help="Ollama server URL (only used with ollama-* backends)")
    parser.add_argument("--agent-variants", type=str, nargs="+", default=None,
                        choices=[
                            "JointFL-Single", "JointFL-Independent", "JointFL-Coupled",
                            "JointFL-Coupled+A", "JointFL-Coupled+B", "JointFL-Coupled++",
                        ],
                        help="Subset of agent variants to run. Default: all 6.")
    args = parser.parse_args()

    # Fail fast on nonsense round counts. Without this, num_rounds=0 would
    # produce 21 consecutive FAIL lines at the top of the log because the
    # underlying ExperimentMetrics.final_accuracy raises IndexError on empty
    # rounds lists — alarming and hard to diagnose from the log alone.
    if args.baseline_rounds < 1:
        parser.error("--baseline-rounds must be >= 1")
    if args.agent_rounds < 1:
        parser.error("--agent-rounds must be >= 1")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(output_dir / "run.log")

    logger.info("=== Pivot experiment run ===")
    logger.info(f"Output        : {output_dir}")
    logger.info(f"Baseline rounds: {args.baseline_rounds}")
    logger.info(f"Agent rounds   : {args.agent_rounds}")
    logger.info(f"Baseline scenarios: {args.baseline_scenarios}")
    logger.info(f"Agent scenarios   : {args.agent_scenarios}")
    logger.info(f"Baseline seeds    : {args.baseline_seeds}")
    logger.info(f"Agent seeds       : {args.agent_seeds}")
    logger.info(
        f"Early stopping    : "
        f"{'DISABLED' if args.disable_early_stopping else f'patience={args.patience}, min_delta={args.min_delta}'}"
    )
    logger.info(f"Model backend     : {args.model_backend}")

    # Build the backend config for agent strategies.  openai backend needs an
    # OPENAI_API_KEY; local/ollama backends use the remote service and need no
    # key. Gate the agent phase accordingly.
    backend_config = None
    if args.model_backend != "openai":
        from run_experiment import MODEL_BACKEND_MAP  # reuse the canonical map
        config_fn = MODEL_BACKEND_MAP[args.model_backend]
        url = args.ollama_url if args.model_backend.startswith("ollama-") else args.vllm_url
        backend_config = config_fn(url)
        logger.info(f"Backend URL       : {backend_config.api_base_url}")
        logger.info(f"Backend model     : {backend_config.model_type}")

    if args.model_backend == "openai":
        has_api_key = load_api_key_if_present()
        if has_api_key:
            logger.info("OPENAI_API_KEY available -- agent phase enabled")
        else:
            logger.warning("No OPENAI_API_KEY in env or .api_keys.json -- skipping agent phase")
        agents_enabled = has_api_key
    else:
        logger.info(f"Non-openai backend ({args.model_backend}) -- agent phase enabled without OPENAI_API_KEY")
        agents_enabled = True

    # Total combo count so the user can sanity-check the plan at launch time
    # instead of having to count from the log output later.
    baseline_combos = 0
    if not args.skip_baselines:
        baseline_combos = (
            len(args.baseline_scenarios) * len(args.baseline_seeds) * len(build_baseline_strategies())
        )
    def _selected_agent_strategies():
        all_pairs = build_agent_strategies(backend_config=backend_config)
        if args.agent_variants is None:
            return all_pairs
        wanted = set(args.agent_variants)
        return [(n, f) for n, f in all_pairs if n in wanted]

    agent_combos = 0
    if not args.skip_agents and agents_enabled:
        agent_combos = (
            len(args.agent_scenarios) * len(args.agent_seeds)
            * len(_selected_agent_strategies())
        )
    logger.info(
        f"Total combos planned: {baseline_combos + agent_combos} "
        f"({baseline_combos} baseline + {agent_combos} agent)"
    )

    results = {"passed": 0, "failed": 0}
    start = time.time()

    if not args.skip_baselines:
        logger.info("--- Phase 1: Baselines ---")
        for scenario in args.baseline_scenarios:
            for seed in args.baseline_seeds:
                for name, factory in build_baseline_strategies():
                    ok = run_one(
                        name, factory, scenario, seed,
                        args.baseline_rounds, output_dir, logger,
                        patience=args.patience,
                        min_delta=args.min_delta,
                        early_stopping_enabled=not args.disable_early_stopping,
                    )
                    results["passed" if ok else "failed"] += 1

    if not args.skip_agents and agents_enabled:
        logger.info("--- Phase 2: Agents ---")
        if args.agent_variants is not None:
            logger.info(f"Agent variants    : {args.agent_variants}")
        for scenario in args.agent_scenarios:
            for seed in args.agent_seeds:
                for name, factory in _selected_agent_strategies():
                    ok = run_one(
                        name, factory, scenario, seed,
                        args.agent_rounds, output_dir, logger,
                        patience=args.patience,
                        min_delta=args.min_delta,
                        early_stopping_enabled=not args.disable_early_stopping,
                    )
                    results["passed" if ok else "failed"] += 1

    total = time.time() - start
    logger.info(
        f"=== Done. passed={results['passed']} failed={results['failed']} "
        f"in {total / 60:.1f} min ==="
    )


if __name__ == "__main__":
    main()
