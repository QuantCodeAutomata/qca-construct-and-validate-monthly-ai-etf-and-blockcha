"""Tests for Experiment 5: Conditional Six-Factor Alpha Models (Ferson-Schadt)."""

import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

sys.path.insert(0, "/workspace/project/src")
from conditional_models import (
    create_interaction_terms,
    prepare_conditioning_variables,
    run_conditional_six_factor_regression,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

DATES_12 = pd.date_range("2018-01-31", periods=12, freq="ME")
DATES_24 = pd.date_range("2018-01-31", periods=24, freq="ME")
DATES_60 = pd.date_range("2018-01-31", periods=60, freq="ME")

RNG = np.random.default_rng(0)


def _make_factors(n: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    return pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.5, 4.0, n),
            "SMB": rng.normal(0.1, 2.0, n),
            "HML": rng.normal(0.1, 2.0, n),
            "RMW": rng.normal(0.2, 1.5, n),
            "CMA": rng.normal(0.1, 1.5, n),
            "Mom": rng.normal(0.3, 3.0, n),
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# test_lagging_removes_first_obs
# ---------------------------------------------------------------------------

def test_lagging_removes_first_obs():
    """Shifting by 1 removes the first valid observation.

    With 12 obs and estimation window starting at the 2nd date,
    the demeaned sample has 11 rows.
    """
    df = pd.DataFrame({"X": np.arange(12.0)}, index=DATES_12)
    est_start = str(DATES_12[1].date())   # skip first (lost to lag)
    est_end = str(DATES_12[-1].date())
    result = prepare_conditioning_variables(df, est_start, est_end)
    assert len(result) == 11, (
        f"Expected 11 observations after lag+restriction, got {len(result)}"
    )


# ---------------------------------------------------------------------------
# test_demeaning_zero_mean
# ---------------------------------------------------------------------------

def test_demeaning_zero_mean():
    """Demeaned series has zero mean over the estimation sample."""
    df = pd.DataFrame({"X": RNG.normal(5.0, 2.0, 24)}, index=DATES_24)
    est_start = str(DATES_24[1].date())
    est_end = str(DATES_24[-1].date())
    result = prepare_conditioning_variables(df, est_start, est_end)
    assert abs(result["X"].mean()) < 1e-10, (
        f"Demeaned mean should be ~0, got {result['X'].mean()}"
    )


# ---------------------------------------------------------------------------
# test_interaction_terms_correct
# ---------------------------------------------------------------------------

def test_interaction_terms_correct():
    """Interaction column = z_lagged_demeaned * Mkt-RF element-wise."""
    z_dm = pd.DataFrame({"TR3M": np.ones(12)}, index=DATES_12)
    mkt = pd.Series(np.arange(1.0, 13.0), index=DATES_12, name="Mkt-RF")
    interactions = create_interaction_terms(z_dm, mkt)

    expected = z_dm["TR3M"] * mkt
    pd.testing.assert_series_equal(
        interactions["z_TR3M_x_MktRF"].rename(None),
        expected.rename(None),
        check_names=False,
    )


# ---------------------------------------------------------------------------
# test_no_contemporaneous_leakage
# ---------------------------------------------------------------------------

def test_no_contemporaneous_leakage():
    """Conditioning variable at time t uses only t-1 information (lagged).

    After lagging, the value at DATES_12[1] equals the original value at DATES_12[0].
    After demeaning, it equals that lagged value minus the sample mean.
    """
    vals = np.arange(12.0)
    df = pd.DataFrame({"Z": vals}, index=DATES_12)
    est_start = str(DATES_12[1].date())
    est_end = str(DATES_12[-1].date())
    result = prepare_conditioning_variables(df, est_start, est_end)

    # The lagged series restricted to [est_start, est_end]
    lagged_restricted = df["Z"].shift(1).loc[est_start:est_end]
    expected_first = lagged_restricted.iloc[0] - lagged_restricted.mean()

    assert abs(result["Z"].iloc[0] - expected_first) < 1e-10, (
        "First observation in demeaned series should correspond to t-1 information only."
    )


# ---------------------------------------------------------------------------
# test_conditional_regression_output
# ---------------------------------------------------------------------------

def test_conditional_regression_output():
    """Conditional regression returns correct keys: alpha, betas, adj_r2, etc."""
    n = 60
    factors = _make_factors(n, DATES_60)
    mkt = factors["Mkt-RF"]
    rng = np.random.default_rng(42)
    excess_ret = pd.Series(
        1.0 + 0.9 * mkt.to_numpy() + rng.normal(0, 3.0, n),
        index=DATES_60,
    )
    z_dm = pd.DataFrame({"TR3M": rng.normal(0, 0.5, n)}, index=DATES_60)
    interactions = create_interaction_terms(z_dm, mkt)

    result = run_conditional_six_factor_regression(excess_ret, factors, interactions, "Test")

    required_keys = ["alpha", "betas", "interaction_coefs", "t_stats", "p_values", "adj_r2", "n_obs"]
    for key in required_keys:
        assert key in result, f"Missing key in result dict: '{key}'"


# ---------------------------------------------------------------------------
# test_conditional_vs_unconditional_alpha_change
# ---------------------------------------------------------------------------

def test_conditional_vs_unconditional_alpha_change():
    """Conditional alpha differs from unconditional when interactions matter.

    We construct returns where a conditioning variable z genuinely drives
    time-variation in the market beta, so the conditional model captures it
    and adjusts the intercept accordingly.
    """
    n = 60
    rng = np.random.default_rng(7)
    mkt = pd.Series(rng.normal(0.5, 4.0, n), index=DATES_60, name="Mkt-RF")
    z = rng.normal(0, 1.0, n)  # conditioning variable

    # True DGP: time-varying beta = 0.9 + 0.8*z
    excess_ret = pd.Series(
        1.5 + (0.9 + 0.8 * z) * mkt.to_numpy() + rng.normal(0, 2.0, n),
        index=DATES_60,
    )
    factors = pd.DataFrame(
        {"Mkt-RF": mkt, "SMB": np.zeros(n), "HML": np.zeros(n),
         "RMW": np.zeros(n), "CMA": np.zeros(n), "Mom": np.zeros(n)},
        index=DATES_60,
    )
    z_dm = pd.DataFrame({"Z": z}, index=DATES_60)
    interactions = create_interaction_terms(z_dm, mkt)

    cond_result = run_conditional_six_factor_regression(excess_ret, factors, interactions, "Cond")
    uncond_result = run_conditional_six_factor_regression(
        excess_ret, factors, pd.DataFrame(index=DATES_60), "Uncond"
    )

    alpha_diff = abs(cond_result["alpha"] - uncond_result["alpha"])
    assert alpha_diff > 0.01, (
        f"Conditional and unconditional alphas should differ meaningfully; "
        f"diff = {alpha_diff:.6f}"
    )
