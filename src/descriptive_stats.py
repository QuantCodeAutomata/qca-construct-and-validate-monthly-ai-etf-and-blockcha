"""Descriptive statistics and correlation analysis for AI/Blockchain ETF study."""

import numpy as np
import pandas as pd


def compute_descriptive_stats(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Table 1-style descriptive statistics.

    For each column:
    - mean: monthly arithmetic mean return in percentage points
    - std: monthly standard deviation of returns (sample std, ddof=1)
    - ratio: mean / std (return-to-risk ratio)

    NaN values are excluded from all calculations (no backfill applied).

    Returns
    -------
    pd.DataFrame
        Shape (3, n_assets), rows = ['mean', 'std', 'ratio'], columns = asset names.

    Target values from paper:
      AI: mean=4.23, std=27.39, ratio=0.15
      Blockchain: mean=5.39, std=36.55, ratio=0.15
    """
    stats = pd.DataFrame(
        index=["mean", "std", "ratio"],
        columns=returns_df.columns,
        dtype=float,
    )
    stats.loc["mean"] = returns_df.mean(skipna=True)
    stats.loc["std"] = returns_df.std(ddof=1, skipna=True)
    stats.loc["ratio"] = stats.loc["mean"] / stats.loc["std"]
    return stats


def compute_correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Table 2-style Pearson correlation matrix over the full sample.

    The result is symmetric with 1.0 on the diagonal and all values in [-1, 1].

    Target correlations from paper:
      AI–Blockchain ~0.21, AI–Russell ~0.27
      Blockchain–benchmarks ~0.22
      Benchmark–benchmark correlations high

    Parameters
    ----------
    returns_df : pd.DataFrame
        Monthly return series (percentage points) for all assets.

    Returns
    -------
    pd.DataFrame
        Square Pearson correlation matrix.
    """
    return returns_df.corr(method="pearson")


def compute_universe_summary(
    ai_etf_returns: pd.DataFrame,
    bc_etf_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-month count of eligible ETFs in each theme.

    Shows how many ETFs contributed to the equal-weight aggregate each month.
    An ETF is considered eligible in a given month if its return is non-NaN
    (i.e., the ETF had already been launched and had trading data).

    Parameters
    ----------
    ai_etf_returns : pd.DataFrame
        DataFrame with one column per AI ETF, rows = months.
    bc_etf_returns : pd.DataFrame
        DataFrame with one column per Blockchain ETF, rows = months.

    Returns
    -------
    pd.DataFrame
        Columns ['AI_count', 'BC_count'], rows = union of both date indices.
    """
    ai_count = ai_etf_returns.notna().sum(axis=1).rename("AI_count")
    bc_count = bc_etf_returns.notna().sum(axis=1).rename("BC_count")
    return pd.concat([ai_count, bc_count], axis=1)


def generate_replication_log(
    descriptive_stats: pd.DataFrame,
    target_values: dict,
) -> dict:
    """Compare computed stats to paper targets and log discrepancies.

    Parameters
    ----------
    descriptive_stats : pd.DataFrame
        Output of :func:`compute_descriptive_stats`.
    target_values : dict
        Example::

            {
                'AI': {'mean': 4.23, 'std': 27.39, 'ratio': 0.15},
                'BC': {'mean': 5.39, 'std': 36.55, 'ratio': 0.15},
            }

    Returns
    -------
    dict
        Nested dict keyed by asset then metric, with keys
        ``computed``, ``target``, ``discrepancy``, ``pct_error``.
    """
    log: dict = {}
    for asset, targets in target_values.items():
        if asset not in descriptive_stats.columns:
            log[asset] = {"error": f"Asset '{asset}' not found in descriptive_stats columns"}
            continue
        asset_log: dict = {}
        for metric, target in targets.items():
            if metric not in descriptive_stats.index:
                continue
            computed = float(descriptive_stats.loc[metric, asset])
            discrepancy = computed - target
            pct_error = (
                round(abs(discrepancy) / abs(target) * 100, 2) if target != 0 else None
            )
            asset_log[metric] = {
                "computed": round(computed, 4),
                "target": float(target),
                "discrepancy": round(discrepancy, 4),
                "pct_error": pct_error,
            }
        log[asset] = asset_log
    return log
