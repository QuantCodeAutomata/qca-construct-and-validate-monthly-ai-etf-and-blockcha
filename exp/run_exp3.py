"""Experiment 3: Static Portfolio Optimisation.

Runs six portfolios (3 pairwise + GMV + Tangency + Risk Parity) on
AI/Blockchain/Russell3000 monthly returns and saves results + plots.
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

# Make src importable when running from project root or exp/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.portfolio_opt import (
    compute_sample_moments,
    compute_realized_portfolio_returns,
    optimize_gmv,
    optimize_pairwise_max_sharpe,
    optimize_risk_parity,
    optimize_tangency,
    summarize_optimization_results,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           '..', 'results')
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'data')
os.makedirs(RESULTS_DIR, exist_ok=True)

ASSETS = ['AI', 'BC', 'RUSSELL3000']
START = '2010-01-01'
END = '2025-03-31'
SEED = 42

# Paper target comparisons
PAPER_TARGETS = {
    'AI+Russell Max Sharpe':  {'w_AI': 0.18, 'w_RUSSELL3000': 0.82, 'sharpe': 0.21},
    'BC+Russell Max Sharpe':  {'w_BC': 0.14, 'w_RUSSELL3000': 0.86},
    'GMV':                    {'w_AI': 0.00, 'w_BC': 0.00, 'w_RUSSELL3000': 1.00},
    'Tangency':               {'w_AI': 0.19, 'w_BC': 0.14, 'w_RUSSELL3000': 0.67, 'sharpe': 0.224},
    'Risk Parity':            {'w_AI': 0.17, 'w_BC': 0.12, 'w_RUSSELL3000': 0.71, 'sharpe': 0.223},
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _synthetic_returns() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range('2010-01', '2025-03', freq='ME')
    n = len(dates)
    # mu and sigma expressed as monthly decimal → multiply by 100 for %
    ai = (4.23 / 100 + 27.39 / 100 * rng.standard_normal(n)) * 100
    bc = (5.39 / 100 + 36.55 / 100 * rng.standard_normal(n)) * 100
    rus = (1.00 / 100 + 4.50 / 100 * rng.standard_normal(n)) * 100
    return pd.DataFrame({'AI': ai, 'BC': bc, 'RUSSELL3000': rus}, index=dates)


def _load_from_csv() -> pd.DataFrame | None:
    csv_path = os.path.join(DATA_DIR, 'master_data.csv')
    if not os.path.exists(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        cols = {c: c for c in df.columns}
        rename = {}
        for c in df.columns:
            cu = c.upper()
            if 'AI' in cu and 'AI' not in rename.values():
                rename[c] = 'AI'
            elif any(k in cu for k in ('BC', 'BLOCK', 'CRYPTO')) and 'BC' not in rename.values():
                rename[c] = 'BC'
            elif 'RUSSELL' in cu and 'RUSSELL3000' not in rename.values():
                rename[c] = 'RUSSELL3000'
        df = df.rename(columns=rename)
        if all(a in df.columns for a in ASSETS):
            return df[ASSETS]
    except Exception:
        pass
    return None


def _download_yfinance() -> pd.DataFrame | None:
    try:
        import subprocess
        subprocess.run(['pip', 'install', 'yfinance', '-q'], check=False,
                       capture_output=True)
        import yfinance as yf

        tickers = {'ARKQ': 'AI', 'BLOK': 'BC', 'IWV': 'RUSSELL3000'}
        frames = {}
        for ticker, col in tickers.items():
            try:
                raw = yf.download(ticker, start=START, end=END,
                                  auto_adjust=True, progress=False)
                if raw.empty:
                    raise ValueError(f'{ticker} empty')
                prices = raw['Close'] if 'Close' in raw.columns else raw.iloc[:, 0]
                monthly = prices.resample('ME').last().dropna()
                ret = monthly.pct_change().dropna() * 100.0
                frames[col] = ret
            except Exception:
                pass

        if not frames:
            return None
        combined = pd.concat(frames, axis=1)
        combined.columns = list(frames.keys())
        combined = combined.dropna()
        return combined if len(combined) >= 12 else None
    except Exception:
        return None


def load_returns() -> tuple[pd.DataFrame, str]:
    """Return (returns_df_pct, source_label)."""
    df = _load_from_csv()
    if df is not None:
        return df, 'master_data.csv'

    df = _download_yfinance()
    if df is not None:
        return df, 'yfinance'

    return _synthetic_returns(), 'synthetic (seed=42)'


# ---------------------------------------------------------------------------
# Performance helpers
# ---------------------------------------------------------------------------

def perf_metrics(returns: pd.Series, rf_pct: float = 0.0) -> dict:
    mean = float(returns.mean())
    vol = float(returns.std())
    sharpe = (mean - rf_pct) / vol if vol > 1e-10 else 0.0
    return {'mean': mean, 'vol': vol, 'sharpe': sharpe}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_weights(all_results: dict, save_path: str) -> None:
    portfolios = list(all_results.keys())
    assets_plot = ASSETS

    data = np.zeros((len(assets_plot), len(portfolios)))
    for j, pname in enumerate(portfolios):
        w = all_results[pname]['weights']
        for i, a in enumerate(assets_plot):
            data[i, j] = w.get(a, 0.0)

    fig, ax = plt.subplots(figsize=(10, 5))
    colours = ['#4C72B0', '#DD8452', '#55A868']
    bottom = np.zeros(len(portfolios))
    for i, a in enumerate(assets_plot):
        ax.bar(portfolios, data[i], bottom=bottom, label=a, color=colours[i])
        bottom += data[i]

    ax.set_ylabel('Portfolio Weight')
    ax.set_title('Experiment 3 – Portfolio Weights')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='upper right')
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f'  Saved weights chart → {save_path}')


def plot_frontier(returns_df: pd.DataFrame, all_results: dict,
                  save_path: str, rf_mean: float = 0.0) -> None:
    """Scatter random portfolios + mark optimised ones on vol–return axes."""
    subset = returns_df[ASSETS].dropna()
    mu = subset.mean().values
    cov = subset.cov().values
    rng = np.random.default_rng(SEED)
    n_sim = 8000

    sim_vols, sim_rets = [], []
    for _ in range(n_sim):
        w = rng.dirichlet(np.ones(3))
        r = float(mu @ w)
        v = float(np.sqrt(w @ cov @ w))
        sim_rets.append(r)
        sim_vols.append(v)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sim_vols, sim_rets, s=3, alpha=0.25, color='lightgray',
               label='Random portfolios')

    markers = {'GMV': 'D', 'Tangency': '*', 'Risk Parity': 's'}
    colours_map = {'GMV': '#DD8452', 'Tangency': '#4C72B0', 'Risk Parity': '#55A868'}
    for pname, res in all_results.items():
        if pname not in markers:
            continue
        ax.scatter(res['volatility'], res['mean_return'],
                   marker=markers[pname], s=120,
                   color=colours_map[pname], zorder=5, label=pname)

    ax.set_xlabel('Monthly Volatility (%)')
    ax.set_ylabel('Monthly Mean Return (%)')
    ax.set_title('Experiment 3 – Efficient Frontier (3-Asset)')
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f'  Saved frontier chart → {save_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print('=' * 60)
    print('Experiment 3: Static Portfolio Optimisation')
    print('=' * 60)

    # 1. Load data
    returns_df, source = load_returns()
    print(f'\nData source : {source}')
    print(f'Period      : {returns_df.index[0].date()} – {returns_df.index[-1].date()}')
    print(f'Obs         : {len(returns_df)} monthly observations')
    print(f'Assets      : {[c for c in returns_df.columns]}')

    # 2. Full-sample moments
    available_assets = [a for a in ASSETS if a in returns_df.columns]
    mu, cov = compute_sample_moments(returns_df[available_assets])
    print('\nSample means (% per month):\n', mu.round(4).to_string())

    # Risk-free rate: use a small fixed monthly rate (≈ 2 % annual / 12)
    rf_mean = 0.17  # % per month

    all_results: dict = {}
    realized_dict: dict = {}

    # 3. Pairwise optimisations
    pairs = [
        ('AI', 'RUSSELL3000', 'AI+Russell Max Sharpe'),
        ('BC', 'RUSSELL3000', 'BC+Russell Max Sharpe'),
        ('AI', 'BC',          'AI+BC Max Sharpe'),
    ]
    for a1, a2, label in pairs:
        if a1 not in returns_df.columns or a2 not in returns_df.columns:
            print(f'  Skipping {label}: missing data')
            continue
        res = optimize_pairwise_max_sharpe(returns_df, a1, a2, rf_mean)
        all_results[label] = res
        realized_dict[label] = compute_realized_portfolio_returns(
            returns_df, res['weights'], [a1, a2])
        print(f'\n{label}:')
        print(f"  Weights : {res['weights']}")
        print(f"  Return  : {res['mean_return']:.4f}%  Vol: {res['volatility']:.4f}%  "
              f"Sharpe: {res['sharpe']:.4f}")

    # 4. Three-asset optimisations
    three_ok = all(a in returns_df.columns for a in ASSETS)
    if three_ok:
        gmv = optimize_gmv(returns_df, ASSETS)
        all_results['GMV'] = gmv
        realized_dict['GMV'] = compute_realized_portfolio_returns(
            returns_df, gmv['weights'], ASSETS)

        tang = optimize_tangency(returns_df, ASSETS, rf_mean)
        all_results['Tangency'] = tang
        realized_dict['Tangency'] = compute_realized_portfolio_returns(
            returns_df, tang['weights'], ASSETS)

        rp = optimize_risk_parity(returns_df, ASSETS)
        all_results['Risk Parity'] = rp
        realized_dict['Risk Parity'] = compute_realized_portfolio_returns(
            returns_df, rp['weights'], ASSETS)

        for label, res in [('GMV', gmv), ('Tangency', tang), ('Risk Parity', rp)]:
            print(f'\n{label}:')
            print(f"  Weights : { {k: round(v,4) for k,v in res['weights'].items()} }")
            print(f"  Return  : {res['mean_return']:.4f}%  Vol: {res['volatility']:.4f}%  "
                  f"Sharpe: {res['sharpe']:.4f}")
    else:
        print('\nSkipping 3-asset optimisations: not all assets available')

    # 5. Paper target comparison
    print('\n--- Paper target comparison ---')
    for pname, targets in PAPER_TARGETS.items():
        if pname not in all_results:
            continue
        res = all_results[pname]
        print(f'\n{pname}:')
        for k, tv in targets.items():
            if k.startswith('w_'):
                asset = k[2:]
                actual = res['weights'].get(asset, 0.0)
                print(f'  {k}: paper={tv:.2f}, actual={actual:.4f}')
            elif k == 'sharpe':
                print(f'  Sharpe: paper={tv:.3f}, actual={res["sharpe"]:.4f}')

    # 6. Summary table
    summary_df = summarize_optimization_results(all_results)
    print('\n--- Optimisation Summary Table ---')
    print(summary_df.to_string())

    # 7. Realized portfolio returns
    realized_df = pd.concat(realized_dict, axis=1)
    realized_df.columns = list(realized_dict.keys())

    print('\n--- Realized Portfolio Performance (realized returns) ---')
    for col in realized_df.columns:
        m = perf_metrics(realized_df[col], rf_pct=rf_mean)
        print(f'  {col}: mean={m["mean"]:.4f}%, vol={m["vol"]:.4f}%, '
              f'sharpe={m["sharpe"]:.4f}')

    # 8. Save results
    summary_path = os.path.join(RESULTS_DIR, 'exp3_optimization_table.csv')
    realized_path = os.path.join(RESULTS_DIR, 'exp3_portfolio_returns.csv')
    log_path = os.path.join(RESULTS_DIR, 'exp3_optimization_log.json')

    summary_df.to_csv(summary_path)
    realized_df.to_csv(realized_path)

    log = {}
    for pname, res in all_results.items():
        r = res.copy()
        r['weights'] = {k: float(v) for k, v in r['weights'].items()}
        r['mean_return'] = float(r['mean_return'])
        r['volatility'] = float(r['volatility'])
        r['sharpe'] = float(r['sharpe'])
        log[pname] = r
    log['_meta'] = {'source': source, 'rf_mean_pct': rf_mean,
                    'n_obs': len(returns_df)}
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)

    print(f'\nSaved: {summary_path}')
    print(f'Saved: {realized_path}')
    print(f'Saved: {log_path}')

    # 9. Visualisations
    weights_png = os.path.join(RESULTS_DIR, 'exp3_weights.png')
    frontier_png = os.path.join(RESULTS_DIR, 'exp3_frontier.png')
    plot_weights(all_results, weights_png)
    if three_ok:
        plot_frontier(returns_df, all_results, frontier_png, rf_mean)

    print('\nExperiment 3 complete.')


if __name__ == '__main__':
    main()
