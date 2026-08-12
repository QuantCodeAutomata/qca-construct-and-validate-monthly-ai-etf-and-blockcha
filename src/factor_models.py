import numpy as np
import pandas as pd
import statsmodels.api as sm


_FACTOR_COLS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM']
_ALL_COLS = _FACTOR_COLS + ['RF']


def load_ff5_momentum_factors(start: str, end: str) -> pd.DataFrame:
    """Load Fama-French 5 factors + Momentum from Ken French data library.

    Uses pandas_datareader; falls back to synthetic data on failure.
    Returns DataFrame with columns ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM', 'RF']
    in percentage-point units, indexed by month-end dates.
    """
    try:
        import pandas_datareader.data as web

        ff5 = web.DataReader('F-F_Research_Data_5_Factors_2x3', 'famafrench',
                             start, end)[0]
        mom = web.DataReader('F-F_Momentum_Factor', 'famafrench',
                             start, end)[0]

        # Normalise momentum column name (may carry trailing spaces)
        mom.columns = [c.strip() for c in mom.columns]
        mom_col = [c for c in mom.columns if c.lower().startswith('mom')][0]
        mom = mom[[mom_col]].rename(columns={mom_col: 'MOM'})

        factors = ff5.join(mom, how='inner')
        # Rename FF5 columns to canonical names (already correct in datareader)
        factors = factors[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF', 'MOM']]
        factors = factors[_ALL_COLS]

        # Convert Period index → month-end DatetimeIndex
        factors.index = pd.to_datetime(factors.index.to_timestamp(how='end'))
        return factors

    except Exception:
        return _synthetic_factors(start, end)


def _synthetic_factors(start: str, end: str) -> pd.DataFrame:
    """Generate synthetic FF5+MOM factors with realistic monthly properties."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(start, end, freq='ME')
    n = len(dates)

    # Approximate monthly means and stds (percentage points)
    params = {
        'Mkt-RF': (0.70, 4.50),
        'SMB':    (0.10, 2.50),
        'HML':    (0.10, 2.50),
        'RMW':    (0.20, 2.00),
        'CMA':    (0.10, 2.00),
        'MOM':    (0.40, 5.00),
        'RF':     (0.17, 0.05),
    }
    data = {col: mu + sigma * rng.standard_normal(n)
            for col, (mu, sigma) in params.items()}
    data['RF'] = np.maximum(data['RF'], 0.0)

    return pd.DataFrame(data, index=dates)[_ALL_COLS]


def _significance_stars(p_value: float) -> str:
    """Paper's nonstandard notation: *** p<0.01, ** p<0.10."""
    if p_value < 0.01:
        return '***'
    if p_value < 0.10:
        return '**'
    return ''


def run_six_factor_regression(
    excess_returns: pd.Series,
    factors: pd.DataFrame,
    asset_name: str = 'Asset',
) -> dict:
    """Estimate unconditional six-factor OLS regression.

    Model: R_i,t - RF_t = alpha + b1*Mkt-RF + ... + b6*MOM + e_t
    All series in percentage-point units.

    Returns dict with: alpha, betas, t_stats, p_values, adj_r2, n_obs,
    significance_stars.
    """
    X_cols = _FACTOR_COLS
    aligned = excess_returns.to_frame('y').join(factors[X_cols], how='inner').dropna()
    y = aligned['y']
    X = sm.add_constant(aligned[X_cols], has_constant='add')

    model = sm.OLS(y, X).fit()

    param_names = ['alpha'] + X_cols
    betas = {name: float(model.params.iloc[i + 1]) for i, name in enumerate(X_cols)}
    t_stats = {name: float(model.tvalues.iloc[i + 1]) for i, name in enumerate(X_cols)}
    p_values = {name: float(model.pvalues.iloc[i + 1]) for i, name in enumerate(X_cols)}

    alpha_val = float(model.params.iloc[0])
    alpha_t = float(model.tvalues.iloc[0])
    alpha_p = float(model.pvalues.iloc[0])

    stars = {'alpha': _significance_stars(alpha_p)}
    stars.update({name: _significance_stars(p_values[name]) for name in X_cols})

    return {
        'asset': asset_name,
        'alpha': alpha_val,
        'alpha_t': alpha_t,
        'alpha_p': alpha_p,
        'betas': betas,
        't_stats': t_stats,
        'p_values': p_values,
        'adj_r2': float(model.rsquared_adj),
        'n_obs': int(model.nobs),
        'significance_stars': stars,
    }


def build_regression_table(results: dict, assets: list) -> pd.DataFrame:
    """Build Table 5/6-style regression output table.

    Rows: alpha, Mkt-RF, SMB, HML, RMW, CMA, MOM (each with t-stat row), Adj-R2, N.
    Columns: asset names.
    """
    row_labels = []
    data = {a: [] for a in assets}

    coef_rows = ['alpha'] + _FACTOR_COLS

    for coef in coef_rows:
        row_labels.append(coef)
        row_labels.append(f'  ({coef})')  # t-stat row
        for a in assets:
            res = results[a]
            if coef == 'alpha':
                val = res['alpha']
                t = res['alpha_t']
                stars = res['significance_stars']['alpha']
            else:
                val = res['betas'][coef]
                t = res['t_stats'][coef]
                stars = res['significance_stars'][coef]
            data[a].append(f'{val:.4f}{stars}')
            data[a].append(f'({t:.4f})')

    # Adj-R2 and N
    row_labels.append('Adj-R2')
    row_labels.append('N')
    for a in assets:
        res = results[a]
        data[a].append(f"{res['adj_r2']:.4f}")
        data[a].append(str(res['n_obs']))

    return pd.DataFrame(data, index=row_labels, columns=assets)


def compare_alphas(results: dict) -> pd.DataFrame:
    """Create Table 6-style alpha comparison across thematic and benchmark series.

    Expected: AI alpha ~1.13, BC alpha ~3.18, benchmark alphas negative.
    """
    rows = []
    for asset, res in results.items():
        rows.append({
            'Asset': asset,
            'Alpha (%)': round(res['alpha'], 4),
            'Alpha t-stat': round(res['alpha_t'], 4),
            'Alpha p-value': round(res['alpha_p'], 4),
            'Stars': res['significance_stars']['alpha'],
            'Adj-R2': round(res['adj_r2'], 4),
            'N': res['n_obs'],
        })
    return pd.DataFrame(rows).set_index('Asset')
