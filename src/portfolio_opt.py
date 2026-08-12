import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier
from scipy.optimize import minimize


def compute_sample_moments(returns_df: pd.DataFrame) -> tuple:
    """Compute full-sample mean vector and covariance matrix.

    Input: returns in percentage points.
    Returns: (mu: pd.Series, cov: pd.DataFrame) in percentage point units.
    """
    mu = returns_df.mean()
    cov = returns_df.cov()
    return mu, cov


def _weights_to_array(weights_dict: dict, assets: list) -> np.ndarray:
    return np.array([weights_dict.get(a, 0.0) for a in assets])


def _normalize_weights(weights_dict: dict) -> dict:
    """Ensure weights sum exactly to 1.0 (fixes PyPortfolioOpt rounding)."""
    total = sum(weights_dict.values())
    if total < 1e-12:
        n = len(weights_dict)
        return {k: 1.0 / n for k in weights_dict}
    return {k: v / total for k, v in weights_dict.items()}


def _portfolio_stats(mu_dec: pd.Series, cov_dec: pd.DataFrame,
                     weights_dict: dict, rf_dec: float) -> tuple:
    """Return (ret_pct, vol_pct, sharpe) from cleaned weight dict."""
    assets = mu_dec.index.tolist()
    w = _weights_to_array(weights_dict, assets)
    ret_dec = float(mu_dec.values @ w)
    vol_dec = float(np.sqrt(max(w @ cov_dec.values @ w, 0.0)))
    sharpe = (ret_dec - rf_dec) / vol_dec if vol_dec > 1e-10 else 0.0
    return ret_dec * 100.0, vol_dec * 100.0, sharpe


def _grid_search_2asset(mu_dec: pd.Series, cov_dec: pd.DataFrame,
                         rf_dec: float, objective: str,
                         n_grid: int = 2000) -> np.ndarray:
    """Fallback grid search for 2-asset portfolio optimisation."""
    mu_arr = mu_dec.values
    cov_arr = cov_dec.values
    w1_grid = np.linspace(0.0, 1.0, n_grid)
    best_w1 = 0.5
    best_val = -np.inf if objective == 'max_sharpe' else np.inf

    for w1 in w1_grid:
        w = np.array([w1, 1.0 - w1])
        port_var = w @ cov_arr @ w
        if port_var < 1e-20:
            continue
        vol = float(np.sqrt(port_var))
        ret = float(mu_arr @ w)
        if objective == 'max_sharpe':
            val = (ret - rf_dec) / vol
            if val > best_val:
                best_val, best_w1 = val, w1
        else:  # min_variance
            if vol < best_val:
                best_val, best_w1 = vol, w1

    return np.array([best_w1, 1.0 - best_w1])


def optimize_pairwise_max_sharpe(
    returns_df: pd.DataFrame,
    asset1: str,
    asset2: str,
    rf_mean: float,
    pairwise_objective: str = 'max_sharpe',
) -> dict:
    """Optimise 2-asset long-only portfolio.

    Returns dict with 'weights', 'mean_return', 'volatility', 'sharpe'.
    Primary: max_sharpe.  Alternative: min_variance.
    Uses EfficientFrontier with weight_bounds=(0, 1).
    Converts % to decimal for EfficientFrontier and back to % for reporting.
    """
    subset = returns_df[[asset1, asset2]].dropna()
    returns_dec = subset / 100.0
    mu_dec = returns_dec.mean()
    cov_dec = returns_dec.cov()
    rf_dec = rf_mean / 100.0

    try:
        ef = EfficientFrontier(mu_dec, cov_dec, weight_bounds=(0, 1))
        if pairwise_objective == 'max_sharpe':
            ef.max_sharpe(risk_free_rate=rf_dec)
        else:
            ef.min_volatility()
        weights_dict = _normalize_weights(dict(ef.clean_weights()))
    except Exception:
        w_arr = _grid_search_2asset(mu_dec, cov_dec, rf_dec, pairwise_objective)
        weights_dict = {asset1: float(w_arr[0]), asset2: float(w_arr[1])}

    ret_pct, vol_pct, sharpe = _portfolio_stats(mu_dec, cov_dec, weights_dict, rf_dec)
    return {'weights': weights_dict, 'mean_return': ret_pct,
            'volatility': vol_pct, 'sharpe': sharpe}


def optimize_gmv(returns_df: pd.DataFrame, assets: list) -> dict:
    """Three-asset long-only Global Minimum Variance portfolio.

    Returns dict with 'weights', 'mean_return', 'volatility', 'sharpe'.
    Uses EfficientFrontier.min_volatility().
    """
    subset = returns_df[assets].dropna()
    returns_dec = subset / 100.0
    mu_dec = returns_dec.mean()
    cov_dec = returns_dec.cov()

    try:
        ef = EfficientFrontier(mu_dec, cov_dec, weight_bounds=(0, 1))
        ef.min_volatility()
        weights_dict = _normalize_weights(dict(ef.clean_weights()))
    except Exception:
        n = len(assets)
        weights_dict = {a: 1.0 / n for a in assets}

    ret_pct, vol_pct, sharpe = _portfolio_stats(mu_dec, cov_dec, weights_dict, rf_dec=0.0)
    return {'weights': weights_dict, 'mean_return': ret_pct,
            'volatility': vol_pct, 'sharpe': sharpe}


def optimize_tangency(
    returns_df: pd.DataFrame,
    assets: list,
    rf_mean: float,
) -> dict:
    """Three-asset long-only Tangency portfolio (max Sharpe).

    Returns dict with 'weights', 'mean_return', 'volatility', 'sharpe'.
    Paper targets: weights ~[0.19, 0.14, 0.67], Sharpe ~0.224.
    """
    subset = returns_df[assets].dropna()
    returns_dec = subset / 100.0
    mu_dec = returns_dec.mean()
    cov_dec = returns_dec.cov()
    rf_dec = rf_mean / 100.0

    try:
        ef = EfficientFrontier(mu_dec, cov_dec, weight_bounds=(0, 1))
        ef.max_sharpe(risk_free_rate=rf_dec)
        weights_dict = _normalize_weights(dict(ef.clean_weights()))
    except Exception:
        n = len(assets)
        weights_dict = {a: 1.0 / n for a in assets}

    ret_pct, vol_pct, sharpe = _portfolio_stats(mu_dec, cov_dec, weights_dict, rf_dec)
    return {'weights': weights_dict, 'mean_return': ret_pct,
            'volatility': vol_pct, 'sharpe': sharpe}


def optimize_risk_parity(returns_df: pd.DataFrame, assets: list) -> dict:
    """Three-asset long-only Risk Parity (Equal Risk Contribution) portfolio.

    Custom scipy minimise implementation.
    Objective: minimise sum_i sum_j (RC_i - RC_j)^2
    where RC_i = w_i * (Cov @ w)_i / (w' @ Cov @ w)

    Uses multiple starting points (equal-weight, inverse-volatility, and
    asset-biased) to avoid boundary local minima.

    Paper targets: weights ~[0.17, 0.12, 0.71], Sharpe ~0.223.
    Returns dict with 'weights', 'mean_return', 'volatility', 'sharpe'.
    """
    subset = returns_df[assets].dropna()
    returns_dec = subset / 100.0
    mu_arr = returns_dec.mean().values
    cov_arr = returns_dec.cov().values
    n = len(assets)

    def risk_contributions(w: np.ndarray) -> np.ndarray:
        port_var = float(w @ cov_arr @ w)
        if port_var < 1e-20:
            return np.ones(n) / n
        return w * (cov_arr @ w) / port_var

    def objective(w: np.ndarray) -> float:
        rc = risk_contributions(w)
        total = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                total += (rc[i] - rc[j]) ** 2
        return total

    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    # Use a non-trivial lower bound to keep solver away from degenerate corners
    bounds = [(1e-4, 1.0)] * n

    # Build starting points: equal-weight, inverse-vol, and asset-biased
    diag_vol = np.sqrt(np.maximum(np.diag(cov_arr), 1e-20))
    w_inv_vol = (1.0 / diag_vol)
    w_inv_vol /= w_inv_vol.sum()

    starts: list[np.ndarray] = [np.ones(n) / n, w_inv_vol]
    for i in range(n):
        w_bias = np.full(n, 0.05)
        w_bias[i] = 1.0 - 0.05 * (n - 1)
        w_bias = np.maximum(w_bias, 1e-4)
        w_bias /= w_bias.sum()
        starts.append(w_bias)

    best_w = np.ones(n) / n
    best_obj = np.inf

    for w0 in starts:
        try:
            result = minimize(
                objective, w0, method='SLSQP',
                bounds=bounds, constraints=constraints,
                options={'ftol': 1e-14, 'maxiter': 3000},
            )
            if result.fun < best_obj:
                best_obj = result.fun
                best_w = result.x
        except Exception:
            pass

    w_opt = np.maximum(best_w, 0.0)
    w_opt /= w_opt.sum()

    weights_dict = {a: float(w_opt[i]) for i, a in enumerate(assets)}
    ret_dec = float(mu_arr @ w_opt)
    vol_dec = float(np.sqrt(max(w_opt @ cov_arr @ w_opt, 0.0)))
    sharpe = ret_dec / vol_dec if vol_dec > 1e-10 else 0.0

    return {
        'weights': weights_dict,
        'mean_return': ret_dec * 100.0,
        'volatility': vol_dec * 100.0,
        'sharpe': sharpe,
    }


def compute_realized_portfolio_returns(
    returns_df: pd.DataFrame,
    weights: dict,
    asset_cols: list,
) -> pd.Series:
    """Apply static weights to monthly returns to get portfolio time series."""
    w_arr = np.array([weights.get(a, 0.0) for a in asset_cols])
    subset = returns_df[asset_cols].dropna()
    port_returns = subset.values @ w_arr
    return pd.Series(port_returns, index=subset.index, name='Portfolio')


def summarize_optimization_results(all_results: dict) -> pd.DataFrame:
    """Create Table 4-style summary with weights, mean, vol, Sharpe for all portfolios."""
    rows = []
    for name, res in all_results.items():
        row = {'Portfolio': name}
        for asset, w in res['weights'].items():
            row[f'w_{asset}'] = round(float(w), 4)
        row['Mean Return (%)'] = round(float(res['mean_return']), 4)
        row['Volatility (%)'] = round(float(res['volatility']), 4)
        row['Sharpe'] = round(float(res['sharpe']), 4)
        rows.append(row)
    return pd.DataFrame(rows).set_index('Portfolio').fillna(0.0)
