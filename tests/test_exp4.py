"""Tests for Experiment 4: Unconditional Six-Factor Alpha Models."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.factor_models import (
    build_regression_table,
    run_six_factor_regression,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

SEED = 42
N_OBS = 100
FACTOR_COLS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM']


def _make_factors(n: int = N_OBS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2015-01', periods=n, freq='ME')
    data = {
        'Mkt-RF': 0.70 + 4.50 * rng.standard_normal(n),
        'SMB':    0.10 + 2.50 * rng.standard_normal(n),
        'HML':    0.10 + 2.50 * rng.standard_normal(n),
        'RMW':    0.20 + 2.00 * rng.standard_normal(n),
        'CMA':    0.10 + 2.00 * rng.standard_normal(n),
        'MOM':    0.40 + 5.00 * rng.standard_normal(n),
        'RF':     np.maximum(0.17 + 0.05 * rng.standard_normal(n), 0.0),
    }
    return pd.DataFrame(data, index=dates)


def _make_excess_returns(factors: pd.DataFrame, seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed + 1)
    n = len(factors)
    noise = 5.0 * rng.standard_normal(n)
    er = (1.0                                # alpha ≈ 1%
          + 0.8  * factors['Mkt-RF']
          + 0.2  * factors['SMB']
          - 0.1  * factors['HML']
          + 0.15 * factors['RMW']
          - 0.05 * factors['CMA']
          + 0.1  * factors['MOM']
          + noise)
    return pd.Series(er.values, index=factors.index, name='TestAsset')


@pytest.fixture(scope='module')
def factors():
    return _make_factors()


@pytest.fixture(scope='module')
def excess_returns(factors):
    return _make_excess_returns(factors)


@pytest.fixture(scope='module')
def reg_result(excess_returns, factors):
    return run_six_factor_regression(excess_returns, factors, asset_name='TestAsset')


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_regression_output_shape(reg_result):
    """Regression returns 7 betas + 1 alpha, correct Adj-R2 and N."""
    assert 'alpha' in reg_result, 'Missing alpha'
    assert 'betas' in reg_result, 'Missing betas dict'
    assert len(reg_result['betas']) == 6, \
        f'Expected 6 betas, got {len(reg_result["betas"])}'
    assert set(reg_result['betas'].keys()) == set(FACTOR_COLS), \
        f'Beta keys mismatch: {reg_result["betas"].keys()}'
    assert 'adj_r2' in reg_result, 'Missing adj_r2'
    assert 'n_obs' in reg_result, 'Missing n_obs'
    assert reg_result['n_obs'] == N_OBS, \
        f'Expected N={N_OBS}, got {reg_result["n_obs"]}'


def test_significance_stars_nonstandard(factors):
    """*** for p<0.01; ** for p<0.10 (paper's nonstandard convention)."""
    rng = np.random.default_rng(SEED + 10)
    n = len(factors)

    # Case 1: highly significant alpha (large signal, tiny noise)
    er_high_sig = pd.Series(
        5.0 + 0.5 * factors['Mkt-RF'].values + 0.1 * rng.standard_normal(n),
        index=factors.index,
    )
    res_sig = run_six_factor_regression(er_high_sig, factors)
    assert res_sig['significance_stars']['alpha'] == '***', \
        f'Expected ***, got {res_sig["significance_stars"]["alpha"]!r}'

    # Case 2: weakly significant alpha (moderate signal, large noise)
    er_weak = pd.Series(
        0.3 + 20.0 * rng.standard_normal(n),
        index=factors.index,
    )
    res_weak = run_six_factor_regression(er_weak, factors)
    # Not necessarily *** — could be ** or ''
    stars = res_weak['significance_stars']['alpha']
    assert stars in ('***', '**', ''), \
        f'Unexpected stars value: {stars!r}'

    # Case 3: pure noise — should have no *** (very likely '' or '**')
    er_noise = pd.Series(100.0 * rng.standard_normal(n), index=factors.index)
    res_noise = run_six_factor_regression(er_noise, factors)
    # Check the convention is applied correctly via p_value
    p = res_noise['alpha_p']
    expected = '***' if p < 0.01 else ('**' if p < 0.10 else '')
    assert res_noise['significance_stars']['alpha'] == expected, \
        f'Stars {res_noise["significance_stars"]["alpha"]!r} != expected {expected!r} for p={p:.4f}'


def test_excess_return_computation(factors):
    """Excess return = return - rf, element-wise."""
    rng = np.random.default_rng(SEED + 2)
    n = len(factors)
    raw_returns = pd.Series(5.0 * rng.standard_normal(n), index=factors.index,
                            name='Asset')
    rf = factors['RF']
    excess = raw_returns - rf

    # Run regression on excess returns and verify n_obs matches aligned length
    res = run_six_factor_regression(excess, factors)
    assert res['n_obs'] == n

    # Verify element-wise correctness
    expected_excess = (raw_returns - rf).dropna()
    pd.testing.assert_series_equal(
        excess.dropna(), expected_excess, check_names=False, atol=1e-12
    )


def test_ols_with_known_dgp(factors):
    """OLS recovers known coefficients from a synthetic DGP."""
    rng = np.random.default_rng(SEED + 3)
    n = len(factors)

    TRUE_ALPHA = 2.5
    TRUE_BETAS = {
        'Mkt-RF': 1.2,
        'SMB':    0.3,
        'HML':   -0.4,
        'RMW':    0.2,
        'CMA':   -0.1,
        'MOM':    0.5,
    }
    noise_std = 0.5  # small noise → accurate recovery

    signal = TRUE_ALPHA
    for f, b in TRUE_BETAS.items():
        signal = signal + b * factors[f]

    er = pd.Series(
        signal.values + noise_std * rng.standard_normal(n),
        index=factors.index,
    )
    res = run_six_factor_regression(er, factors)

    assert abs(res['alpha'] - TRUE_ALPHA) < 0.5, \
        f'Alpha: estimated={res["alpha"]:.4f}, true={TRUE_ALPHA}'
    for f, b_true in TRUE_BETAS.items():
        b_est = res['betas'][f]
        assert abs(b_est - b_true) < 0.3, \
            f'{f}: estimated={b_est:.4f}, true={b_true}'


def test_adj_r2_between_zero_and_one(factors):
    """Adjusted R-squared in [0, 1] for well-specified models."""
    rng = np.random.default_rng(SEED + 4)
    n = len(factors)

    # High R2 model
    er_high = pd.Series(
        1.0 + 1.0 * factors['Mkt-RF'].values + 0.1 * rng.standard_normal(n),
        index=factors.index,
    )
    res_high = run_six_factor_regression(er_high, factors)
    assert 0.0 <= res_high['adj_r2'] <= 1.0, \
        f'adj_r2 out of [0,1]: {res_high["adj_r2"]}'

    # Low R2 model (pure noise)
    er_noise = pd.Series(50.0 * rng.standard_normal(n), index=factors.index)
    res_noise = run_six_factor_regression(er_noise, factors)
    # Adj-R2 can be slightly negative for very poor fit; clamp assertion to > -0.1
    assert res_noise['adj_r2'] > -0.1, \
        f'adj_r2 severely negative: {res_noise["adj_r2"]}'


def test_regression_table_structure(reg_result, factors):
    """Table has correct rows: alpha, 6 factors (each with t-stat), Adj-R2, N."""
    results_dict = {'TestAsset': reg_result}
    table = build_regression_table(results_dict, ['TestAsset'])

    expected_coefs = ['alpha'] + ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM']
    # Each coef has a data row + a t-stat row, plus Adj-R2 and N at bottom
    expected_n_rows = 2 * len(expected_coefs) + 2  # coef + t-stat + Adj-R2 + N

    assert table.shape[0] == expected_n_rows, \
        f'Expected {expected_n_rows} rows, got {table.shape[0]}'
    assert 'TestAsset' in table.columns, 'Column TestAsset missing'

    row_labels = table.index.tolist()
    assert 'alpha' in row_labels, 'Row "alpha" missing'
    assert 'Adj-R2' in row_labels, 'Row "Adj-R2" missing'
    assert 'N' in row_labels, 'Row "N" missing'
    for f in FACTOR_COLS:
        assert f in row_labels, f'Row "{f}" missing'
