"""Experiment 4: Unconditional Six-Factor Alpha Models.

Runs Fama-French 5-factor + Momentum OLS for AI, BC, SP1500_IT,
NASDAQ_TECH and RUSSELL3000 monthly excess returns; saves tables + plots.
"""

import json
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.factor_models import (
    build_regression_table,
    compare_alphas,
    load_ff5_momentum_factors,
    run_six_factor_regression,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

START = '2010-01-01'
END   = '2025-03-31'
SEED  = 42

ASSET_LABELS = ['AI', 'BC', 'SP1500_IT', 'NASDAQ_TECH', 'RUSSELL3000']

# Paper targets
PAPER_TARGETS = {
    'AI':          {'alpha': 1.13, 'adj_r2': 0.04},
    'BC':          {'alpha': 3.18, 'adj_r2': 0.04},
    'SP1500_IT':   {'alpha': None},   # expected negative
    'NASDAQ_TECH': {'alpha': None},
    'RUSSELL3000': {'alpha': None},
}

FACTOR_COLS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM']


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _synthetic_returns_exp4() -> pd.DataFrame:
    """Synthetic monthly returns (% per month) for all five series."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, END, freq='ME')
    n = len(dates)

    params = {
        'AI':          (4.23 / 100, 27.39 / 100),
        'BC':          (5.39 / 100, 36.55 / 100),
        'SP1500_IT':   (1.20 / 100,  5.00 / 100),
        'NASDAQ_TECH': (1.30 / 100,  5.50 / 100),
        'RUSSELL3000': (1.00 / 100,  4.50 / 100),
    }
    data = {col: (mu + sigma * rng.standard_normal(n)) * 100
            for col, (mu, sigma) in params.items()}
    return pd.DataFrame(data, index=dates)


def _download_ticker(ticker: str, start: str, end: str) -> pd.Series | None:
    """Download monthly return (%) for a single ticker via yfinance."""
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end,
                          auto_adjust=True, progress=False)
        if raw.empty:
            return None
        prices = raw['Close'] if 'Close' in raw.columns else raw.iloc[:, 0]
        monthly = prices.resample('ME').last().dropna()
        ret = monthly.pct_change().dropna() * 100.0
        return ret if len(ret) >= 12 else None
    except Exception:
        return None


def load_asset_returns() -> tuple[pd.DataFrame, str]:
    """Load monthly % returns for all five series."""
    try:
        import subprocess
        subprocess.run(['pip', 'install', 'yfinance', '-q'], check=False,
                       capture_output=True)

        ticker_map = {
            'AI':          ['BOTZ', 'ARKQ'],
            'BC':          ['BLOK'],
            'SP1500_IT':   ['XLK'],
            'NASDAQ_TECH': ['QQQ'],
            'RUSSELL3000': ['IWV'],
        }
        frames: dict[str, pd.Series] = {}
        for label, tickers in ticker_map.items():
            for t in tickers:
                s = _download_ticker(t, START, END)
                if s is not None:
                    frames[label] = s
                    break

        if len(frames) == len(ASSET_LABELS):
            combined = pd.concat(frames, axis=1).dropna()
            if len(combined) >= 24:
                combined.columns = list(frames.keys())
                return combined[ASSET_LABELS], 'yfinance'
    except Exception:
        pass

    return _synthetic_returns_exp4(), 'synthetic (seed=42)'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print('=' * 60)
    print('Experiment 4: Unconditional Six-Factor Alpha Models')
    print('=' * 60)

    # 1. Load asset returns
    returns_df, source_ret = load_asset_returns()
    print(f'\nReturn data : {source_ret}')
    print(f'Period      : {returns_df.index[0].date()} – {returns_df.index[-1].date()}')
    print(f'Obs         : {len(returns_df)} monthly obs')

    # 2. Load FF5+MOM factors
    # pandas_datareader expects string dates; use returns period boundaries
    fstart = str(returns_df.index[0].date())
    fend   = str(returns_df.index[-1].date())
    factors = load_ff5_momentum_factors(fstart, fend)
    if 'RF' in factors.columns:
        src_factors = 'famafrench' if 'synthetic' not in source_ret else 'synthetic'
    else:
        src_factors = 'synthetic'
    print(f'Factor data : {src_factors}')
    print(f'Factor cols : {factors.columns.tolist()}')

    # 3. Compute excess returns
    # Align returns_df index to match factors (month-end → month-end)
    returns_me = returns_df.copy()
    returns_me.index = returns_me.index.normalize()

    factors_me = factors.copy()
    factors_me.index = factors_me.index.normalize()

    common_idx = returns_me.index.intersection(factors_me.index)
    if len(common_idx) < 12:
        # Relax: match year-month only
        ret_ym = returns_me.copy()
        ret_ym.index = ret_ym.index.to_period('M').to_timestamp('ME')
        fac_ym = factors_me.copy()
        fac_ym.index = fac_ym.index.to_period('M').to_timestamp('ME')
        common_idx = ret_ym.index.intersection(fac_ym.index)
        returns_aligned = ret_ym.loc[common_idx]
        factors_aligned = fac_ym.loc[common_idx]
    else:
        returns_aligned = returns_me.loc[common_idx]
        factors_aligned = factors_me.loc[common_idx]

    rf_series = factors_aligned['RF']  # % per month

    print(f'\nCommon period: {returns_aligned.index[0].date()} – '
          f'{returns_aligned.index[-1].date()}  ({len(returns_aligned)} obs)')

    excess_returns: dict[str, pd.Series] = {}
    for col in ASSET_LABELS:
        if col in returns_aligned.columns:
            exc = returns_aligned[col] - rf_series
            exc.name = col
            excess_returns[col] = exc

    # 4. Run six-factor OLS for each series
    reg_results: dict[str, dict] = {}
    for col, er in excess_returns.items():
        res = run_six_factor_regression(er, factors_aligned, asset_name=col)
        reg_results[col] = res
        print(f'\n{col}:')
        print(f"  alpha={res['alpha']:.4f}% {res['significance_stars']['alpha']}  "
              f"t={res['alpha_t']:.4f}  adj-R2={res['adj_r2']:.4f}  "
              f"N={res['n_obs']}")
        beta_str = '  '.join(f"{k}={v:.3f}" for k, v in res['betas'].items())
        print(f'  betas: {beta_str}')

    # 5. Paper target comparison
    print('\n--- Paper target comparison ---')
    for col, targets in PAPER_TARGETS.items():
        if col not in reg_results:
            continue
        res = reg_results[col]
        print(f'\n{col}:')
        if targets.get('alpha') is not None:
            print(f"  Alpha: paper={targets['alpha']:.2f}, actual={res['alpha']:.4f}")
        if targets.get('adj_r2') is not None:
            print(f"  Adj-R2: paper={targets['adj_r2']:.2f}, actual={res['adj_r2']:.4f}")

    # Note from paper
    print('\nNote: Paper text cites negative MOM for AI, but Table 5 shows '
          f"AI MOM={reg_results.get('AI', {}).get('betas', {}).get('MOM', float('nan')):.3f} "
          '(internal inconsistency documented in paper).')

    # 6. Build regression and alpha tables
    available = [a for a in ASSET_LABELS if a in reg_results]
    reg_table = build_regression_table(reg_results, available)
    alpha_table = compare_alphas(reg_results)

    print('\n--- Regression Table (Table 5/6 style) ---')
    print(reg_table.to_string())

    print('\n--- Alpha Comparison Table ---')
    print(alpha_table.to_string())

    # 7. Diagnostics dict
    diagnostics: dict = {}
    for col, res in reg_results.items():
        diagnostics[col] = {
            'alpha': float(res['alpha']),
            'alpha_t': float(res['alpha_t']),
            'alpha_p': float(res['alpha_p']),
            'betas': {k: float(v) for k, v in res['betas'].items()},
            't_stats': {k: float(v) for k, v in res['t_stats'].items()},
            'p_values': {k: float(v) for k, v in res['p_values'].items()},
            'adj_r2': float(res['adj_r2']),
            'n_obs': int(res['n_obs']),
            'significance_stars': res['significance_stars'],
        }

    # 8. Save results
    factor_table_path = os.path.join(RESULTS_DIR, 'exp4_factor_table.csv')
    alpha_table_path  = os.path.join(RESULTS_DIR, 'exp4_alpha_comparison.csv')
    diag_path         = os.path.join(RESULTS_DIR, 'exp4_regression_diagnostics.json')

    reg_table.to_csv(factor_table_path)
    alpha_table.to_csv(alpha_table_path)
    with open(diag_path, 'w') as f:
        json.dump(diagnostics, f, indent=2)

    print(f'\nSaved: {factor_table_path}')
    print(f'Saved: {alpha_table_path}')
    print(f'Saved: {diag_path}')

    # 9. Coefficient plot with 95% CI
    _plot_factor_loadings(reg_results, available,
                          os.path.join(RESULTS_DIR, 'exp4_factor_loadings.png'))

    print('\nExperiment 4 complete.')


def _plot_factor_loadings(reg_results: dict, assets: list,
                          save_path: str) -> None:
    """Coefficient plot: one panel per asset, six-factor betas + alpha + 95% CI."""
    n_assets = len(assets)
    fig, axes = plt.subplots(1, n_assets, figsize=(4 * n_assets, 5),
                             sharey=False)
    if n_assets == 1:
        axes = [axes]

    coef_labels = ['alpha'] + FACTOR_COLS
    colours = plt.cm.tab10(np.linspace(0, 1, len(coef_labels)))

    for ax, asset in zip(axes, assets):
        res = reg_results[asset]
        coefs, terrs = [], []
        for coef in coef_labels:
            if coef == 'alpha':
                c = res['alpha']
                t = res['alpha_t']
            else:
                c = res['betas'][coef]
                t = res['t_stats'][coef]
            n = res['n_obs']
            se = abs(c / t) if abs(t) > 1e-10 else 0.0
            ci = 1.96 * se  # ≈ 95 % CI
            coefs.append(c)
            terrs.append(ci)

        y_pos = np.arange(len(coef_labels))
        ax.barh(y_pos, coefs, xerr=terrs, align='center',
                color=colours, alpha=0.75, ecolor='black', capsize=3)
        ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(coef_labels)
        ax.set_xlabel('Coefficient (% / %)')
        ax.set_title(asset)

    fig.suptitle('Experiment 4 – Six-Factor Loadings (± 95% CI)', fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f'  Saved factor loadings → {save_path}')


if __name__ == '__main__':
    main()
