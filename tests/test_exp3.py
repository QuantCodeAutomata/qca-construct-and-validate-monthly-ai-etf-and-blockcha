"""Tests for Experiment 3: Static Portfolio Optimisation."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.portfolio_opt import (
    compute_realized_portfolio_returns,
    compute_sample_moments,
    optimize_gmv,
    optimize_pairwise_max_sharpe,
    optimize_risk_parity,
    optimize_tangency,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SEED = 42
N_OBS = 120  # 10 years of monthly data
ASSETS = ['AI', 'BC', 'RUSSELL']


def _make_returns(seed: int = SEED, n: int = N_OBS) -> pd.DataFrame:
    """Generate synthetic monthly % returns with realistic properties."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2015-01', periods=n, freq='ME')
    ai  = 4.23 + 27.39 * rng.standard_normal(n)
    bc  = 5.39 + 36.55 * rng.standard_normal(n)
    rus = 1.00 +  4.50 * rng.standard_normal(n)
    return pd.DataFrame({'AI': ai, 'BC': bc, 'RUSSELL': rus}, index=dates)


@pytest.fixture(scope='module')
def returns_df():
    return _make_returns()


@pytest.fixture(scope='module')
def gmv_result(returns_df):
    return optimize_gmv(returns_df, ASSETS)


@pytest.fixture(scope='module')
def tangency_result(returns_df):
    rf_mean = 0.17
    return optimize_tangency(returns_df, ASSETS, rf_mean)


@pytest.fixture(scope='module')
def rp_result(returns_df):
    return optimize_risk_parity(returns_df, ASSETS)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWeightsSumToOne:
    """All optimised portfolio weights sum to 1 (within tolerance 1e-6)."""

    def test_pairwise_max_sharpe(self, returns_df):
        res = optimize_pairwise_max_sharpe(returns_df, 'AI', 'RUSSELL', rf_mean=0.17)
        total = sum(res['weights'].values())
        assert abs(total - 1.0) < 1e-6, f'Weights sum = {total}'

    def test_pairwise_min_variance(self, returns_df):
        res = optimize_pairwise_max_sharpe(returns_df, 'BC', 'RUSSELL',
                                           rf_mean=0.17,
                                           pairwise_objective='min_variance')
        total = sum(res['weights'].values())
        assert abs(total - 1.0) < 1e-6, f'Weights sum = {total}'

    def test_gmv(self, gmv_result):
        total = sum(gmv_result['weights'].values())
        assert abs(total - 1.0) < 1e-6, f'Weights sum = {total}'

    def test_tangency(self, tangency_result):
        total = sum(tangency_result['weights'].values())
        assert abs(total - 1.0) < 1e-6, f'Weights sum = {total}'

    def test_risk_parity(self, rp_result):
        total = sum(rp_result['weights'].values())
        assert abs(total - 1.0) < 1e-6, f'Weights sum = {total}'


class TestWeightsNonnegative:
    """All weights >= 0 (long-only constraint)."""

    def test_pairwise(self, returns_df):
        res = optimize_pairwise_max_sharpe(returns_df, 'AI', 'RUSSELL', rf_mean=0.17)
        assert all(w >= -1e-8 for w in res['weights'].values()), \
            f'Negative weight found: {res["weights"]}'

    def test_gmv(self, gmv_result):
        assert all(w >= -1e-8 for w in gmv_result['weights'].values())

    def test_tangency(self, tangency_result):
        assert all(w >= -1e-8 for w in tangency_result['weights'].values())

    def test_risk_parity(self, rp_result):
        assert all(w >= -1e-8 for w in rp_result['weights'].values())


def test_gmv_lower_volatility(returns_df, gmv_result):
    """GMV portfolio volatility <= equal-weight portfolio volatility."""
    subset = returns_df[ASSETS].dropna()
    cov = subset.cov().values
    n = len(ASSETS)

    w_eq = np.ones(n) / n
    vol_eq = float(np.sqrt(w_eq @ cov @ w_eq))

    w_gmv = np.array([gmv_result['weights'].get(a, 0.0) for a in ASSETS])
    vol_gmv = float(np.sqrt(w_gmv @ cov @ w_gmv))

    assert vol_gmv <= vol_eq + 1e-6, \
        f'GMV vol ({vol_gmv:.4f}) > equal-weight vol ({vol_eq:.4f})'


def test_risk_parity_equal_contributions(returns_df, rp_result):
    """Risk Parity: all risk contributions approximately equal (within 10% of 1/n)."""
    subset = returns_df[ASSETS].dropna()
    cov = subset.cov().values / (100 ** 2)   # convert %^2 → decimal^2
    n = len(ASSETS)

    w = np.array([rp_result['weights'].get(a, 0.0) for a in ASSETS])
    port_var = float(w @ cov @ w)
    if port_var < 1e-20:
        pytest.skip('Portfolio variance too small to evaluate RC')

    rc = w * (cov @ w) / port_var
    target = 1.0 / n
    tol = 0.10  # within 10 percentage points of equal share

    for i, a in enumerate(ASSETS):
        assert abs(rc[i] - target) < tol, \
            f'RC[{a}] = {rc[i]:.4f}, expected ~{target:.4f} (tol={tol})'


def test_sharpe_tangency_vs_gmv(returns_df, tangency_result, gmv_result):
    """Tangency portfolio Sharpe >= GMV Sharpe (using consistent rf)."""
    rf_mean = 0.17  # % per month

    # Re-compute GMV Sharpe with the same rf
    subset = returns_df[ASSETS].dropna()
    mu = subset.mean()
    cov = subset.cov()

    def sharpe_with_rf(weights_dict):
        w = np.array([weights_dict.get(a, 0.0) for a in ASSETS])
        ret = float(mu.values @ w)
        vol = float(np.sqrt(w @ cov.values @ w))
        return (ret - rf_mean) / vol if vol > 1e-10 else 0.0

    sr_tang = sharpe_with_rf(tangency_result['weights'])
    sr_gmv  = sharpe_with_rf(gmv_result['weights'])

    assert sr_tang >= sr_gmv - 1e-4, \
        f'Tangency Sharpe ({sr_tang:.4f}) < GMV Sharpe ({sr_gmv:.4f})'


def test_realized_returns_correct(returns_df):
    """Realized portfolio returns == weighted sum of component returns."""
    weights = {'AI': 0.3, 'BC': 0.3, 'RUSSELL': 0.4}
    port = compute_realized_portfolio_returns(returns_df, weights, ASSETS)

    subset = returns_df[ASSETS].dropna()
    w_arr = np.array([weights[a] for a in ASSETS])
    expected = pd.Series(subset.values @ w_arr, index=subset.index)

    pd.testing.assert_series_equal(port.rename(None), expected,
                                   check_names=False, atol=1e-10)


def test_covariance_positive_semidefinite(returns_df):
    """Sample covariance matrix eigenvalues >= -1e-10 (PSD)."""
    _, cov = compute_sample_moments(returns_df[ASSETS])
    eigenvalues = np.linalg.eigvalsh(cov.values)
    assert np.all(eigenvalues >= -1e-10), \
        f'Negative eigenvalue found: {eigenvalues.min():.6e}'
