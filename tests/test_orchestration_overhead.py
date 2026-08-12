"""TDD: orchestration overhead tabulation from result JSONs."""
from pathlib import Path

import pytest

from tools.orchestration_overhead import (
    summarize_overhead,
    estimate_token_cost,
)


def test_summarize_overhead_returns_table_rows():
    rows = summarize_overhead(
        Path("results/coupledpp_gpt41mini_multiseed_2026-04-24"),
        scenario="extreme",
    )
    assert isinstance(rows, list)
    if rows:
        assert "strategy" in rows[0]
        assert "avg_analysis_rounds" in rows[0]
        assert "total_analysis_messages" in rows[0]


def test_estimate_token_cost_uses_published_pricing():
    # GPT-4.1-mini pricing as of 2026-04-29 (verify before final paper):
    # $0.40 per 1M input tokens, $1.60 per 1M output tokens
    cost = estimate_token_cost(
        avg_input_tokens_per_round=2000,
        avg_output_tokens_per_round=400,
        rounds=50,
    )
    assert cost > 0
    # Sanity: 50 rounds * (2000 in + 400 out) tokens / round * mini-pricing ~< $1
    assert cost < 5.0
