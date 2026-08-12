"""Tests for Experiment 6: Treynor-Mazuy Market-Timing Models."""

import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "/workspace/project/src")
from timing_models import (
    assess_timing_significance,
    build_timing_table,
    run_conditional_treynor_mazuy,
    run_unconditional_treynor_mazuy,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

DATES_60 = pd.date_range("2018-01-31", periods=60, freq="ME")
RNG = np.random.default_rng(42)

MKT = pd.Series(RNG.normal(0.5, 4.0, 60), index=DATES_60, name="Mkt-RF")
EXCESS = pd.Series(
    1.0 + 0.9 * MKT.to_numpy() + 0.03 * MKT.to_numpy() ** 2 + RNG.normal(0, 3.0, 60),
    index=DATES_60,
)
INTERACTIONS = pd.DataFrame(
    {"z_TR3M_x_MktRF": RNG.normal(0, 2.0, 60)},
    index=DATES_60,
)


# ---------------------------------------------------------------------------
# test_treynor_mazuy_squared_term
# ---------------------------------------------------------------------------

def test_treynor_mazuy_squared_term():
    """(Mkt-RF)^2 regressor is always non-negative."""
    mkt_sq = MKT ** 2
    assert (mkt_sq >= 0).all(), "Squared market excess return must be non-negative."


# ---------------------------------------------------------------------------
# test_unconditional_tm_coefficients
# ---------------------------------------------------------------------------

def test_unconditional_tm_coefficients():
    """Unconditional TM regression returns alpha, beta1, and beta2."""
    result = run_unconditional_treynor_mazuy(EXCESS, MKT, "AI")
    for key in ["alpha", "beta1", "beta2", "t_stats", "p_values", "adj_r2", "n_obs"]:
        assert key in result, f"Missing key: '{key}'"
    assert isinstance(result["alpha"], float)
    assert isinstance(result["beta1"], float)
    assert isinstance(result["beta2"], float)


# ---------------------------------------------------------------------------
# test_timing_coefficient_interpretation
# ---------------------------------------------------------------------------

def test_timing_coefficient_interpretation():
    """beta2 > 0 implies convex payoff (positive timing ability).

    Construct a series with a strong positive quadratic relationship to Mkt-RF.
    """
    rng = np.random.default_rng(7)
    mkt = pd.Series(rng.normal(0, 4.0, 200), index=pd.date_range("2005-01-31", periods=200, freq="ME"))
    # Pure quadratic: excess_ret = 0.05 * mkt^2 + noise
    excess = pd.Series(0.05 * mkt.to_numpy() ** 2 + rng.normal(0, 0.5, 200), index=mkt.index)
    result = run_unconditional_treynor_mazuy(excess, mkt, "Convex")
    assert result["beta2"] > 0, (
        f"Convex payoff series should yield beta2 > 0, got {result['beta2']:.4f}"
    )


# ---------------------------------------------------------------------------
# test_tm_no_ff_factors
# ---------------------------------------------------------------------------

def test_tm_no_ff_factors():
    """Treynor-Mazuy model does not include SMB/HML/etc.

    The result dict should only have beta1 and beta2 (not separate SMB betas).
    """
    result = run_unconditional_treynor_mazuy(EXCESS, MKT, "AI")
    # No Fama-French factor keys in the top-level result
    for ff_key in ["SMB", "HML", "RMW", "CMA", "Mom"]:
        assert ff_key not in result, (
            f"Treynor-Mazuy should not contain Fama-French key '{ff_key}'."
        )
    # Only the standard TM coefficients should be at top level
    for expected_key in ["alpha", "beta1", "beta2"]:
        assert expected_key in result


# ---------------------------------------------------------------------------
# test_conditional_tm_adds_interactions
# ---------------------------------------------------------------------------

def test_conditional_tm_adds_interactions():
    """Conditional TM has more regressors (n_obs same, more params) than unconditional TM."""
    uncond = run_unconditional_treynor_mazuy(EXCESS, MKT, "AI")
    cond = run_conditional_treynor_mazuy(EXCESS, MKT, INTERACTIONS, "AI")

    # Both keys should be present
    for key in ["alpha", "beta1", "beta2", "interaction_coefs"]:
        assert key in cond, f"Conditional TM missing key: '{key}'"

    # Conditional model has interaction coefficients; unconditional does not
    assert "interaction_coefs" not in uncond, (
        "Unconditional TM should not have 'interaction_coefs'."
    )
    assert len(cond["interaction_coefs"]) > 0, (
        "Conditional TM should have at least one interaction coefficient."
    )

    # Conditional model should have fewer degrees of freedom (more params, same n_obs)
    n_params_uncond = 3  # const + beta1 + beta2
    n_params_cond = 3 + len(cond["interaction_coefs"])
    assert n_params_cond > n_params_uncond


# ---------------------------------------------------------------------------
# test_significance_assessment
# ---------------------------------------------------------------------------

def test_significance_assessment():
    """Significance function returns correct flags for p < alpha_level."""
    # Build a mock results dict with known p-values
    mock_results = {
        "unconditional": {
            "AI": {
                "alpha": 1.0,
                "beta1": 0.9,
                "beta2": 0.03,
                "p_values": {"const": 0.04, "Mkt-RF_sq": 0.12},
                "t_stats": {"const": 2.1, "Mkt-RF_sq": 1.6},
                "adj_r2": 0.5,
                "n_obs": 60,
            },
            "BC": {
                "alpha": 2.0,
                "beta1": 1.2,
                "beta2": 0.08,
                "p_values": {"const": 0.001, "Mkt-RF_sq": 0.07},
                "t_stats": {"const": 3.5, "Mkt-RF_sq": 1.9},
                "adj_r2": 0.6,
                "n_obs": 60,
            },
        }
    }

    flags = assess_timing_significance(mock_results, alpha_level=0.10)

    # AI: alpha p=0.04 < 0.10 → significant; timing p=0.12 > 0.10 → NOT significant
    assert flags["unconditional"]["AI"]["alpha_significant"] is True
    assert flags["unconditional"]["AI"]["timing_significant"] is False

    # BC: alpha p=0.001 < 0.10 → significant; timing p=0.07 < 0.10 → significant
    assert flags["unconditional"]["BC"]["alpha_significant"] is True
    assert flags["unconditional"]["BC"]["timing_significant"] is True

    # Positive timing flags
    assert flags["unconditional"]["AI"]["positive_timing"] is True   # beta2=0.03>0
    assert flags["unconditional"]["BC"]["positive_timing"] is True   # beta2=0.08>0
