"""Pytest tests for Experiment 1 – Descriptive Statistics and Correlations."""

import numpy as np
import pandas as pd
import pytest

from src.descriptive_stats import (
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_universe_summary,
    generate_replication_log,
)


# ---------------------------------------------------------------------------
# test_descriptive_stats_shape
# ---------------------------------------------------------------------------

def test_descriptive_stats_shape():
    """Stats table has exactly 3 rows (mean, std, ratio) and correct columns."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"AssetA": rng.normal(5.0, 10.0, 120), "AssetB": rng.normal(2.0, 6.0, 120)}
    )
    stats = compute_descriptive_stats(df)

    assert stats.shape == (3, 2), f"Expected (3, 2), got {stats.shape}"
    assert list(stats.index) == ["mean", "std", "ratio"]
    assert list(stats.columns) == ["AssetA", "AssetB"]


# ---------------------------------------------------------------------------
# test_return_to_risk_ratio_exact
# ---------------------------------------------------------------------------

def test_return_to_risk_ratio_exact():
    """ratio row equals mean/std exactly for every column."""
    data = pd.DataFrame({"X": [1.0, 2.0, 3.0, 4.0, 5.0]})
    stats = compute_descriptive_stats(data)

    expected_mean = np.mean([1.0, 2.0, 3.0, 4.0, 5.0])          # 3.0
    expected_std = np.std([1.0, 2.0, 3.0, 4.0, 5.0], ddof=1)    # sample std
    expected_ratio = expected_mean / expected_std

    assert abs(stats.loc["mean", "X"] - expected_mean) < 1e-10
    assert abs(stats.loc["std", "X"] - expected_std) < 1e-10
    assert abs(stats.loc["ratio", "X"] - expected_ratio) < 1e-10


# ---------------------------------------------------------------------------
# test_correlation_matrix_properties
# ---------------------------------------------------------------------------

def test_correlation_matrix_properties():
    """Correlation matrix is symmetric, diagonal == 1, all values in [-1, 1]."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "A": rng.normal(0, 1, 100),
            "B": rng.normal(0, 2, 100),
            "C": rng.normal(0, 3, 100),
        }
    )
    corr = compute_correlation_matrix(df)

    # Symmetric
    np.testing.assert_array_almost_equal(corr.values, corr.values.T, decimal=12)

    # Diagonal == 1
    np.testing.assert_array_almost_equal(np.diag(corr.values), np.ones(3), decimal=12)

    # All values in [-1, 1]
    assert np.all(corr.values >= -1.0 - 1e-10)
    assert np.all(corr.values <= 1.0 + 1e-10)


# ---------------------------------------------------------------------------
# test_no_backfill
# ---------------------------------------------------------------------------

def test_no_backfill():
    """NaN values before ETF inception are not forward- or back-filled.

    The mean must be computed only over the three valid observations,
    not over five (which would include the two leading NaN positions).
    """
    data = pd.DataFrame({"ETF": [np.nan, np.nan, 1.0, 2.0, 3.0]})
    stats = compute_descriptive_stats(data)

    # Mean of the three valid values only
    expected_mean = np.mean([1.0, 2.0, 3.0])
    assert abs(stats.loc["mean", "ETF"] - expected_mean) < 1e-10

    # Std of the three valid values only (ddof=1)
    expected_std = np.std([1.0, 2.0, 3.0], ddof=1)
    assert abs(stats.loc["std", "ETF"] - expected_std) < 1e-10


# ---------------------------------------------------------------------------
# test_theme_aggregation_equal_weight
# ---------------------------------------------------------------------------

def test_theme_aggregation_equal_weight():
    """Universe summary counts non-NaN ETFs per month correctly."""
    ai_etfs = pd.DataFrame(
        {"ETF1": [1.0, 2.0, np.nan], "ETF2": [2.0, np.nan, 3.0]}
    )
    bc_etfs = pd.DataFrame({"ETF3": [1.0, np.nan, np.nan]})

    summary = compute_universe_summary(ai_etfs, bc_etfs)

    # AI counts: month 0 → 2 ETFs, month 1 → 1 ETF, month 2 → 1 ETF
    assert summary.loc[0, "AI_count"] == 2
    assert summary.loc[1, "AI_count"] == 1
    assert summary.loc[2, "AI_count"] == 1

    # BC counts: month 0 → 1 ETF, months 1 & 2 → 0 ETFs
    assert summary.loc[0, "BC_count"] == 1
    assert summary.loc[1, "BC_count"] == 0
    assert summary.loc[2, "BC_count"] == 0


# ---------------------------------------------------------------------------
# test_descriptive_stats_with_known_inputs
# ---------------------------------------------------------------------------

def test_descriptive_stats_with_known_inputs():
    """Deterministic input with exact mean=5.0 and std=10.0 yields ratio=0.5."""
    rng = np.random.default_rng(42)
    n = 200
    z = rng.standard_normal(n)
    # Normalise to exactly mean=0, std=1 (sample), then shift/scale
    z = (z - z.mean()) / z.std(ddof=1)
    data = 5.0 + z * 10.0   # exact sample mean=5, sample std=10

    df = pd.DataFrame({"X": data})
    stats = compute_descriptive_stats(df)

    assert abs(stats.loc["mean", "X"] - 5.0) < 1e-10
    assert abs(stats.loc["std", "X"] - 10.0) < 1e-10
    assert abs(stats.loc["ratio", "X"] - 0.5) < 1e-10


# ---------------------------------------------------------------------------
# test_replication_log_discrepancy
# ---------------------------------------------------------------------------

def test_replication_log_discrepancy():
    """generate_replication_log reports zero discrepancy when computed == target."""
    # Build a DataFrame whose mean and std for 'AI' match PAPER_TARGETS exactly
    target_mean, target_std = 4.23, 27.39
    rng = np.random.default_rng(7)
    n = 300
    z = rng.standard_normal(n)
    z = (z - z.mean()) / z.std(ddof=1)
    ai_series = target_mean + z * target_std
    stats = compute_descriptive_stats(pd.DataFrame({"AI": ai_series}))

    targets = {"AI": {"mean": target_mean, "std": target_std, "ratio": target_mean / target_std}}
    log = generate_replication_log(stats, targets)

    # Discrepancy should be essentially zero (floating-point exact construction)
    assert abs(log["AI"]["mean"]["discrepancy"]) < 1e-8
    assert abs(log["AI"]["std"]["discrepancy"]) < 1e-8

    # Missing asset returns an error key
    log_missing = generate_replication_log(stats, {"MISSING": {"mean": 1.0}})
    assert "error" in log_missing["MISSING"]
