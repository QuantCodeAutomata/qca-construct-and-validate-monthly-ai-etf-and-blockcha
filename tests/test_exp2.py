"""Pytest tests for Experiment 2 – Risk-Adjusted Performance Metrics."""

import numpy as np
import pandas as pd
import pytest

from src.performance_metrics import (
    compute_all_metrics,
    compute_omega_ratio,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    construct_equal_weight_portfolios,
)


# ---------------------------------------------------------------------------
# test_sharpe_ratio_formula
# ---------------------------------------------------------------------------

def test_sharpe_ratio_formula():
    """Sharpe = mean(R - Rf) / std(R, ddof=1) with known numeric values."""
    returns = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    risk_free = pd.Series([0.5, 0.5, 0.5, 0.5, 0.5])

    # mean(excess) = mean([0.5, 1.5, 2.5, 3.5, 4.5]) = 2.5
    # std(R, ddof=1) = std([1,2,3,4,5], ddof=1) = sqrt(2.5)
    expected_mean_excess = 2.5
    expected_std_r = np.std([1.0, 2.0, 3.0, 4.0, 5.0], ddof=1)
    expected_sharpe = expected_mean_excess / expected_std_r

    sharpe = compute_sharpe_ratio(returns, risk_free)
    assert abs(sharpe - expected_sharpe) < 1e-10


# ---------------------------------------------------------------------------
# test_sortino_ratio_edge_cases
# ---------------------------------------------------------------------------

def test_sortino_ratio_edge_cases():
    """Sortino is inf when all returns are above target; finite when returns are negative."""
    # All positive → no downside → Sortino = +inf
    pos_returns = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    sortino_pos = compute_sortino_ratio(pos_returns, target=0.0)
    assert np.isinf(sortino_pos) and sortino_pos > 0, "Expected +inf for all-positive returns"

    # All negative returns
    neg_returns = pd.Series([-1.0, -2.0, -3.0])
    # excess = [-1, -2, -3], downside_variance = mean([1, 4, 9]) = 14/3
    expected_mean = float(np.mean([-1.0, -2.0, -3.0]))            # -2.0
    expected_dd = float(np.sqrt(np.mean([1.0, 4.0, 9.0])))        # sqrt(14/3)
    expected_sortino = expected_mean / expected_dd

    sortino_neg = compute_sortino_ratio(neg_returns, target=0.0)
    assert abs(sortino_neg - expected_sortino) < 1e-10


# ---------------------------------------------------------------------------
# test_omega_ratio_threshold
# ---------------------------------------------------------------------------

def test_omega_ratio_threshold():
    """Omega = sum(gains) / sum(losses) with known return distribution."""
    returns = pd.Series([-1.0, 0.0, 1.0, 2.0, 3.0])
    # gains above 0: 1 + 2 + 3 = 6
    # losses below 0: 1
    # Omega = 6 / 1 = 6.0
    omega = compute_omega_ratio(returns, threshold=0.0)
    assert abs(omega - 6.0) < 1e-10

    # Shift threshold to 1.0
    # gains above 1: max(-1-1,0)+max(0-1,0)+max(1-1,0)+max(2-1,0)+max(3-1,0) = 0+0+0+1+2 = 3
    # losses below 1: max(1-(-1),0)+max(1-0,0)+max(1-1,0)+...              = 2+1+0+0+0 = 3
    # Omega = 3 / 3 = 1.0
    omega_t1 = compute_omega_ratio(returns, threshold=1.0)
    assert abs(omega_t1 - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# test_portfolio_weights_sum_to_one
# ---------------------------------------------------------------------------

def test_portfolio_weights_sum_to_one():
    """Each portfolio's weights sum to 1, verified via constant-return arithmetic."""
    n = 50
    df = pd.DataFrame(
        {
            "AI": np.full(n, 2.0),
            "BC": np.full(n, 4.0),
            "RUSSELL3000": np.full(n, 1.0),
        }
    )
    ports = construct_equal_weight_portfolios(df)

    # Port_A = 0.5*2 + 0.5*1 = 1.5  → weights sum: 0.5+0.5=1
    assert abs(ports["Port_A"].mean() - 1.5) < 1e-12
    # Port_B = 0.5*4 + 0.5*1 = 2.5  → 0.5+0.5=1
    assert abs(ports["Port_B"].mean() - 2.5) < 1e-12
    # Port_C = 0.5*2 + 0.5*4 = 3.0  → 0.5+0.5=1
    assert abs(ports["Port_C"].mean() - 3.0) < 1e-12
    # Port_D = (2+4+1)/3 = 7/3      → 1/3+1/3+1/3=1
    assert abs(ports["Port_D"].mean() - 7.0 / 3.0) < 1e-12


# ---------------------------------------------------------------------------
# test_portfolio_arithmetic_consistency
# ---------------------------------------------------------------------------

def test_portfolio_arithmetic_consistency():
    """Port_D mean equals (AI_mean + BC_mean + RU_mean) / 3 exactly."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "AI": rng.normal(4.23, 27.39, 180),
            "BC": rng.normal(5.39, 36.55, 180),
            "RUSSELL3000": rng.normal(1.0, 4.5, 180),
        }
    )
    ports = construct_equal_weight_portfolios(df)

    expected_d = (df["AI"].mean() + df["BC"].mean() + df["RUSSELL3000"].mean()) / 3.0
    assert abs(ports["Port_D"].mean() - expected_d) < 1e-10

    expected_a = 0.5 * df["AI"].mean() + 0.5 * df["RUSSELL3000"].mean()
    assert abs(ports["Port_A"].mean() - expected_a) < 1e-10

    expected_b = 0.5 * df["BC"].mean() + 0.5 * df["RUSSELL3000"].mean()
    assert abs(ports["Port_B"].mean() - expected_b) < 1e-10

    expected_c = 0.5 * df["AI"].mean() + 0.5 * df["BC"].mean()
    assert abs(ports["Port_C"].mean() - expected_c) < 1e-10


# ---------------------------------------------------------------------------
# test_metrics_with_zero_returns
# ---------------------------------------------------------------------------

def test_metrics_with_zero_returns():
    """All-zero returns yield nan or 0 for Sharpe; nan or inf for Sortino/Omega."""
    zeros = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
    rf_zeros = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])

    # Sharpe: std(zeros) = 0 → NaN
    sharpe = compute_sharpe_ratio(zeros, rf_zeros)
    assert np.isnan(sharpe), f"Expected nan, got {sharpe}"

    # Sortino: excess = 0, downside_variance = 0, mean_excess = 0 → NaN (0/0)
    sortino = compute_sortino_ratio(zeros, target=0.0)
    assert np.isnan(sortino) or np.isinf(sortino) or sortino == 0.0, (
        f"Unexpected Sortino value: {sortino}"
    )

    # Omega: gains=0, losses=0 → NaN (0/0)
    omega = compute_omega_ratio(zeros, threshold=0.0)
    assert np.isnan(omega) or np.isinf(omega) or omega == 0.0, (
        f"Unexpected Omega value: {omega}"
    )


# ---------------------------------------------------------------------------
# test_omega_ratio_mathematical_property
# ---------------------------------------------------------------------------

def test_omega_ratio_mathematical_property():
    """Omega > 1 iff mean(R) > threshold; Omega < 1 when mean(R) < threshold."""
    # mean = 1.0 > 0 = threshold → Omega > 1
    returns_pos = pd.Series([-1.0, 0.0, 1.0, 2.0, 3.0])   # mean = 1.0
    omega_pos = compute_omega_ratio(returns_pos, threshold=0.0)
    assert omega_pos > 1.0, f"Expected Omega > 1, got {omega_pos}"

    # mean = -1.0 < 0 = threshold → Omega < 1
    returns_neg = pd.Series([-3.0, -2.0, -1.0, 0.0, 1.0])  # mean = -1.0
    omega_neg = compute_omega_ratio(returns_neg, threshold=0.0)
    assert omega_neg < 1.0, f"Expected Omega < 1, got {omega_neg}"

    # Omega above threshold should be reciprocal of Omega below when symmetric
    sym = pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0])  # mean = 0
    omega_sym = compute_omega_ratio(sym, threshold=0.0)
    assert abs(omega_sym - 1.0) < 1e-10, f"Expected Omega ≈ 1 for zero-mean series, got {omega_sym}"
