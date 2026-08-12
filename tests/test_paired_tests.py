"""TDD: paired-test reporting for multi-seed comparisons."""
import json
from pathlib import Path

from tools.paired_tests import paired_t_test, wilcoxon_signed_rank, bootstrap_ci_diff


def test_paired_t_test_three_seeds():
    coupled = [0.605, 0.602, 0.591]
    single = [0.596, 0.582, 0.569]
    result = paired_t_test(coupled, single)
    assert "t" in result and "p_one_sided" in result and "n" in result
    assert result["n"] == 3
    assert result["t"] > 0  # coupled > single per all seeds
    assert 0.0 < result["p_one_sided"] < 1.0


def test_wilcoxon_three_seeds_min_p_is_documented():
    coupled = [0.605, 0.602, 0.591]
    single = [0.596, 0.582, 0.569]
    result = wilcoxon_signed_rank(coupled, single)
    assert "W" in result and "p_two_sided" in result
    # With N=3, Wilcoxon's minimum two-sided p is 0.25 — note this in output.
    assert result["min_p_at_n"] == 0.25


def test_bootstrap_ci_returns_lower_upper():
    coupled = [0.605, 0.602, 0.591]
    single = [0.596, 0.582, 0.569]
    ci = bootstrap_ci_diff(coupled, single, n_bootstrap=1000, seed=0)
    assert "lo" in ci and "hi" in ci
    assert ci["lo"] < ci["hi"]
