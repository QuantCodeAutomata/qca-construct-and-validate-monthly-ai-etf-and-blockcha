"""Tests for Experiment 7: VaR and CVaR Downside Risk Analysis."""

import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, "/workspace/project/src")
from tail_risk import (
    compute_historical_cvar,
    compute_historical_var,
    compute_parametric_cvar,
    compute_parametric_var,
    validate_var_cvar_relationship,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)
NORMAL_RETURNS = pd.Series(RNG.normal(0.5, 4.0, 500))
LOSS_HEAVY = pd.Series([-10.0, -8.0, -5.0, -3.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


# ---------------------------------------------------------------------------
# test_var_negative
# ---------------------------------------------------------------------------

def test_var_negative():
    """Historical VaR is negative (represents a loss) for a typical return series.

    For a series with a positive mean and moderate volatility the 5th percentile
    will be a negative number.
    """
    var = compute_historical_var(NORMAL_RETURNS, 0.95)
    assert var < 0, f"VaR should be negative (loss), got {var:.4f}"


# ---------------------------------------------------------------------------
# test_cvar_le_var
# ---------------------------------------------------------------------------

def test_cvar_le_var():
    """CVaR <= VaR (CVaR is more negative = larger expected loss in the tail)."""
    var = compute_historical_var(NORMAL_RETURNS, 0.95)
    cvar = compute_historical_cvar(NORMAL_RETURNS, 0.95)
    assert cvar <= var, (
        f"CVaR ({cvar:.4f}) should be <= VaR ({var:.4f}) — "
        "CVaR represents a larger loss (more negative)."
    )


# ---------------------------------------------------------------------------
# test_historical_var_known_distribution
# ---------------------------------------------------------------------------

def test_historical_var_known_distribution():
    """With a large N(0,1) sample the 5th percentile is near -1.645."""
    rng = np.random.default_rng(0)
    sample = pd.Series(rng.normal(0, 1, 10_000))
    var = compute_historical_var(sample, 0.95)
    # Theoretical z_{0.05} ≈ -1.6449; empirical should be within ±0.10
    assert abs(var - (-1.6449)) < 0.10, (
        f"Expected VaR near -1.645 for N(0,1), got {var:.4f}"
    )


# ---------------------------------------------------------------------------
# test_cvar_is_mean_of_tail
# ---------------------------------------------------------------------------

def test_cvar_is_mean_of_tail():
    """CVaR equals the mean of returns at or below the VaR threshold."""
    series = pd.Series([-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0])
    var = compute_historical_var(series, 0.95)
    tail = series[series <= var]
    expected_cvar = float(tail.mean())
    obtained_cvar = compute_historical_cvar(series, 0.95)
    assert abs(obtained_cvar - expected_cvar) < 1e-10, (
        f"CVaR should be mean of tail ({expected_cvar:.4f}), got {obtained_cvar:.4f}"
    )


# ---------------------------------------------------------------------------
# test_95_confidence_matches_5th_percentile
# ---------------------------------------------------------------------------

def test_95_confidence_matches_5th_percentile():
    """At 95% confidence the VaR equals the 5th percentile of the distribution."""
    sample = pd.Series(np.arange(1.0, 101.0))   # uniform 1..100
    var = compute_historical_var(sample, 0.95)
    expected = float(np.percentile(sample, 5.0, method="linear"))
    assert abs(var - expected) < 1e-10, (
        f"95% VaR should match 5th percentile ({expected:.4f}), got {var:.4f}"
    )


# ---------------------------------------------------------------------------
# test_parametric_var_formula
# ---------------------------------------------------------------------------

def test_parametric_var_formula():
    """Parametric VaR = mu + sigma * norm.ppf(0.05)."""
    rng = np.random.default_rng(1)
    sample = pd.Series(rng.normal(1.0, 3.0, 1_000))
    mu = float(sample.mean())
    sigma = float(sample.std(ddof=1))
    z = stats.norm.ppf(0.05)              # = norm.ppf(1 - 0.95) for left tail
    expected = mu + sigma * z
    obtained = compute_parametric_var(sample, 0.95)
    assert abs(obtained - expected) < 1e-10, (
        f"Parametric VaR formula mismatch: expected {expected:.6f}, got {obtained:.6f}"
    )


# ---------------------------------------------------------------------------
# test_var_cvar_relationship_validates_correctly
# ---------------------------------------------------------------------------

def test_var_cvar_relationship_validates_correctly():
    """validate_var_cvar_relationship returns True when CVaR <= VaR (both negative)."""
    # Valid: CVaR more negative than VaR
    assert validate_var_cvar_relationship(-8.0, -10.0) is True, (
        "CVaR=-10.0 <= VaR=-8.0 should be valid (True)."
    )
    # Valid: CVaR equal to VaR (edge case)
    assert validate_var_cvar_relationship(-8.0, -8.0) is True, (
        "CVaR == VaR should be valid (True)."
    )
    # Invalid: CVaR less negative (smaller loss) than VaR
    assert validate_var_cvar_relationship(-8.0, -5.0) is False, (
        "CVaR=-5.0 > VaR=-8.0 should be invalid (False)."
    )
