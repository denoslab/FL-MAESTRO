#!/usr/bin/env python
"""CLI entry point for JointFL experiments.

Usage:
    # Run all baselines on one scenario
    python run_experiment.py --scenario heterogeneous --baselines-only

    # Run JointFL-Coupled on one scenario
    python run_experiment.py --scenario heterogeneous --strategy coupled

    # Run all strategies on all scenarios
    python run_experiment.py --all

    # Run ablation study (Single vs Independent vs Coupled)
    python run_experiment.py --scenario heterogeneous --ablation

    # Quick test (2 rounds, 1 seed)
    python run_experiment.py --scenario heterogeneous --baselines-only --quick
"""
import argparse
import copy
import json
import logging
import os
import sys

from src.experiment.scenarios import ALL_SCENARIOS, get_scenario, ScenarioConfig
from src.experiment.runner import run_experiment, run_all_experiments
from src.experiment.analysis import (
    print_results_table,
    plot_convergence,
    plot_ablation,
    save_all_results,
)
from src.experiment.metrics import ExperimentMetrics
from src.agent.schemas import TopologyType
from src.agent.specialists import ModelBackendConfig

# Baselines (no API key needed)
from src.baselines.fedavg import FedAvg
from src.baselines.topology_best import TopologyBestFixed
from src.baselines.resource_aware import ResourceAware
from src.baselines.pipeline import PipelineIndependent
from src.baselines.rule_based import RuleBasedJoint

# Load API keys from .api_keys.json if present
_keys_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".api_keys.json")
if os.path.exists(_keys_path):
    with open(_keys_path) as _f:
        for _k, _v in json.load(_f).items():
            if _v:
                os.environ[_k] = _v

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def get_baseline_strategies():
    """Create all baseline strategy instances."""
    return [
        FedAvg(),
        TopologyBestFixed(topology=TopologyType.HIERARCHICAL),
        ResourceAware(),
        PipelineIndependent(),
        RuleBasedJoint(),
    ]


DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")

MODEL_BACKEND_MAP = {
    "local-qwen": lambda url: ModelBackendConfig(
        platform_name="vllm",
        model_type="Qwen/Qwen2.5-7B-Instruct",
        api_base_url=url,
    ),
    "local-mistral": lambda url: ModelBackendConfig(
        platform_name="vllm",
        model_type="mistralai/Mistral-7B-Instruct-v0.3",
        api_base_url=url,
    ),
    "local-llama": lambda url: ModelBackendConfig(
        platform_name="vllm",
        model_type="meta-llama/Llama-3.1-8B-Instruct",
        api_base_url=url,
    ),
    "ollama-gemma4-e4b": lambda url: ModelBackendConfig(
        platform_name="ollama",
        model_type="gemma4:e4b-64k",
        api_base_url=url,
    ),
    "ollama-qwen3-122b-moe": lambda url: ModelBackendConfig(
        platform_name="ollama",
        model_type="qwen3.5:122b-a10b-q4_K_M",
        api_base_url=url,
    ),
    "ollama-qwen3-35b": lambda url: ModelBackendConfig(
        platform_name="ollama",
        model_type="qwen3.5:35b",
        api_base_url=url,
    ),
}


def get_agent_strategies(variant: str = "coupled", backend_config: ModelBackendConfig | None = None):
    """Create JointFL agent strategy with optional backend config."""
    from src.agent.coordinator import (
        JointFLCoupled, JointFLSingle, JointFLIndependent, JointFLCoupledPlusPlus,
    )

    kwargs = {"backend_config": backend_config} if backend_config else {}
    if variant == "coupled":
        return [JointFLCoupled(max_analysis_rounds=3, **kwargs)]
    elif variant == "single":
        return [JointFLSingle(**kwargs)]
    elif variant == "independent":
        return [JointFLIndependent(**kwargs)]
    elif variant == "coupledpp":
        return [JointFLCoupledPlusPlus(max_analysis_rounds=3, **kwargs)]
    elif variant == "coupled-a":
        return [JointFLCoupledPlusPlus(
            max_analysis_rounds=3,
            multithreshold_enabled=True,
            negotiation_enabled=False,
            **kwargs,
        )]
    elif variant == "coupled-b":
        return [JointFLCoupledPlusPlus(
            max_analysis_rounds=3,
            multithreshold_enabled=False,
            negotiation_enabled=True,
            **kwargs,
        )]
    elif variant == "all":
        return [
            JointFLSingle(**kwargs),
            JointFLIndependent(**kwargs),
            JointFLCoupled(max_analysis_rounds=3, **kwargs),
            JointFLCoupledPlusPlus(max_analysis_rounds=3, **kwargs),
        ]
    elif variant == "coupledpp-ablation":
        return [
            JointFLCoupled(max_analysis_rounds=3, **kwargs),
            JointFLCoupledPlusPlus(
                max_analysis_rounds=3, multithreshold_enabled=True, negotiation_enabled=False, **kwargs,
            ),
            JointFLCoupledPlusPlus(
                max_analysis_rounds=3, multithreshold_enabled=False, negotiation_enabled=True, **kwargs,
            ),
            JointFLCoupledPlusPlus(max_analysis_rounds=3, **kwargs),
        ]
    else:
        raise ValueError(f"Unknown variant: {variant}")


def main():
    parser = argparse.ArgumentParser(description="JointFL Experiment Runner")
    parser.add_argument("--scenario", type=str, help="Scenario name (or 'all')")
    parser.add_argument("--strategy", type=str, default=None,
                        choices=["coupled", "single", "independent",
                                 "coupledpp", "coupled-a", "coupled-b",
                                 "all", "coupledpp-ablation"],
                        help="Agent strategy: coupled/single/independent/"
                             "coupledpp/coupled-a/coupled-b/all/"
                             "coupledpp-ablation")
    parser.add_argument("--baselines-only", action="store_true",
                        help="Run only baselines (no API key needed)")
    parser.add_argument("--ablation", action="store_true",
                        help="Run ablation study (single vs independent vs coupled)")
    parser.add_argument("--all", action="store_true",
                        help="Run all strategies on all scenarios")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 5 rounds, 1 seed")
    parser.add_argument("--rounds", type=int, default=None,
                        help="Override number of rounds (takes precedence over --quick)")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Override seeds")
    parser.add_argument("--model-backend", type=str, default="openai",
                        choices=[
                            "openai",
                            "local-qwen", "local-mistral", "local-llama",
                            "ollama-gemma4-e4b", "ollama-qwen3-122b-moe",
                            "ollama-qwen3-35b",
                        ],
                        help="LLM backend for agent strategies")
    parser.add_argument("--vllm-url", type=str, default="http://localhost:8000/v1",
                        help="vLLM server URL (only used with local-* backends)")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL,
                        help=f"Ollama server URL (only used with ollama-* backends, default {DEFAULT_OLLAMA_URL})")

    args = parser.parse_args()

    # Determine scenarios
    if args.all or args.scenario == "all":
        scenarios = ALL_SCENARIOS
    elif args.scenario:
        scenarios = [get_scenario(args.scenario)]
    else:
        parser.print_help()
        print("\nAvailable scenarios: " + ", ".join(s.name for s in ALL_SCENARIOS))
        return

    # Deep-copy scenarios to avoid mutating module-level constants
    scenarios = [copy.deepcopy(s) for s in scenarios]

    # Quick mode: reduce rounds and seeds
    if args.quick:
        for s in scenarios:
            s.num_rounds = 5
            s.seeds = [42]
        logger.info("Quick mode: 5 rounds, 1 seed")

    # Override seeds
    if args.seeds:
        for s in scenarios:
            s.seeds = args.seeds

    # Override rounds (after --quick so --rounds takes precedence)
    if args.rounds is not None:
        for s in scenarios:
            s.num_rounds = args.rounds
        logger.info(f"Rounds override: {args.rounds} rounds")

    # Build model backend config
    backend_config = None
    if args.model_backend != "openai":
        config_fn = MODEL_BACKEND_MAP[args.model_backend]
        url = args.ollama_url if args.model_backend.startswith("ollama-") else args.vllm_url
        backend_config = config_fn(url)

    # Determine strategies
    strategies = []
    if args.baselines_only:
        strategies = get_baseline_strategies()
    elif args.ablation:
        strategies = get_agent_strategies("all", backend_config=backend_config)
    elif args.strategy:
        strategies = get_agent_strategies(args.strategy, backend_config=backend_config)
    elif args.all:
        strategies = get_baseline_strategies() + get_agent_strategies("all", backend_config=backend_config)
    else:
        # Default: baselines only
        strategies = get_baseline_strategies()

    logger.info(f"Strategies: {[s.name for s in strategies]}")
    logger.info(f"Scenarios: {[s.name for s in scenarios]}")

    # Run experiments
    all_results = run_all_experiments(strategies, scenarios, args.output)

    # Print results
    for scenario in scenarios:
        print_results_table(all_results, scenario.name)

    # Generate plots
    for scenario in scenarios:
        plot_convergence(all_results, scenario.name, f"{args.output}/{scenario.name}_convergence.png")
        if args.ablation or args.all:
            plot_ablation(all_results, scenario.name, f"{args.output}/{scenario.name}_ablation.png")

    # Save aggregate results
    save_all_results(all_results, args.output)

    logger.info(f"\nAll results saved to {args.output}/")


if __name__ == "__main__":
    main()
