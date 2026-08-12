"""Risk-adjusted performance metrics for AI/Blockchain ETF study."""

import numpy as np
import pandas as pd


def compute_sharpe_ratio(returns: pd.Series, risk_free: pd.Series) -> float:
    """Monthly Sharpe ratio (not annualised).

    Formula: mean(R - Rf) / std(R, ddof=1)

    The risk-free series is forward-filled to match the returns index before
    computing excess returns.  Returns ``np.nan`` when std(R) == 0.

    Parameters
    ----------
    returns : pd.Series
        Monthly return series in percentage points.
    risk_free : pd.Series
        Monthly risk-free rate series in percentage points (same units).

    Returns
    -------
    float
    """
    rf_aligned = risk_free.reindex(returns.index).ffill()
    excess = returns - rf_aligned
    std_r = returns.std(ddof=1)
    if std_r == 0 or np.isnan(std_r):
        return np.nan
    return float(excess.mean() / std_r)


def compute_sortino_ratio(returns: pd.Series, target: float = 0.0) -> float:
    """Monthly Sortino ratio (not annualised).

    Formula: mean(R - target) / sqrt(mean(min(R - target, 0)^2))

    - Returns ``np.inf``  when downside deviation is zero and mean excess > 0.
    - Returns ``np.nan``  when downside deviation is zero and mean excess == 0
      (0 / 0 case, e.g. all returns equal to target).

    Parameters
    ----------
    returns : pd.Series
        Monthly return series in percentage points.
    target : float
        Minimum acceptable return threshold (default 0 % monthly).

    Returns
    -------
    float
    """
    excess = returns - target
    downside = np.minimum(excess.values, 0.0)
    downside_variance = float(np.mean(downside ** 2))

    if downside_variance == 0.0:
        mean_excess = float(excess.mean())
        return np.inf if mean_excess > 0.0 else np.nan
    return float(excess.mean() / np.sqrt(downside_variance))


def compute_omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    """Omega ratio using the empirical monthly distribution.

    Formula: sum(max(R - tau, 0)) / sum(max(tau - R, 0))

    - Returns ``np.inf``  when losses == 0 and gains > 0.
    - Returns ``np.nan``  when both gains and losses are zero (0 / 0 case).

    Parameters
    ----------
    returns : pd.Series
        Monthly return series in percentage points.
    threshold : float
        Return threshold tau (default 0 % monthly).

    Returns
    -------
    float
    """
    gains = float(np.maximum(returns.values - threshold, 0.0).sum())
    losses = float(np.maximum(threshold - returns.values, 0.0).sum())

    if losses == 0.0:
        return np.inf if gains > 0.0 else np.nan
    return gains / losses


def compute_all_metrics(
    returns_df: pd.DataFrame,
    risk_free: pd.Series,
    sortino_target: float = 0.0,
    omega_threshold: float = 0.0,
) -> pd.DataFrame:
    """Compute Sharpe, Sortino, and Omega for every column in *returns_df*.

    NaN observations in each column are dropped before computing metrics.
    The risk-free series is forward-filled to align with each column's valid
    observations.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly return series (percentage points), one column per asset.
    risk_free : pd.Series
        Monthly risk-free rate in percentage points.
    sortino_target : float
        Threshold for Sortino computation (default 0 %).
    omega_threshold : float
        Threshold for Omega computation (default 0 %).

    Returns
    -------
    pd.DataFrame
        Shape (3, n_assets), rows = ['Sharpe', 'Sortino', 'Omega'].
    """
    results: dict = {}
    for col in returns_df.columns:
        r = returns_df[col].dropna()
        rf = risk_free.reindex(r.index).ffill().fillna(0.0)
        results[col] = {
            "Sharpe": compute_sharpe_ratio(r, rf),
            "Sortino": compute_sortino_ratio(r, sortino_target),
            "Omega": compute_omega_ratio(r, omega_threshold),
        }
    return pd.DataFrame(results, index=["Sharpe", "Sortino", "Omega"])


def construct_equal_weight_portfolios(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Construct the four paper-defined mixed portfolios (monthly rebalancing).

    Required columns in *returns_df*: ``'AI'``, ``'BC'``, ``'RUSSELL3000'``.

    Portfolios
    ----------
    Port_A : 50 % AI  + 50 % Russell 3000
    Port_B : 50 % BC  + 50 % Russell 3000
    Port_C : 50 % AI  + 50 % BC
    Port_D : 1/3 AI   + 1/3 BC  + 1/3 Russell 3000

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly return series in percentage points.

    Returns
    -------
    pd.DataFrame
        Four portfolio return series, same index as *returns_df*.
    """
    ai = returns_df["AI"]
    bc = returns_df["BC"]
    ru = returns_df["RUSSELL3000"]
    return pd.DataFrame(
        {
            "Port_A": 0.5 * ai + 0.5 * ru,
            "Port_B": 0.5 * bc + 0.5 * ru,
            "Port_C": 0.5 * ai + 0.5 * bc,
            "Port_D": (ai + bc + ru) / 3.0,
        }
    )
