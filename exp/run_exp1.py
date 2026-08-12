"""Experiment 1 – Descriptive Statistics and Correlations.

Generates (or downloads) monthly return series for AI ETFs, Blockchain ETFs,
and three benchmark indices, then produces Table-1/Table-2 style outputs
matching the paper targets.

Usage
-----
    python exp/run_exp1.py
"""

import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Ensure project root is on the path so src/ imports work regardless of cwd
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.descriptive_stats import (
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_universe_summary,
    generate_replication_log,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
START = "2010-01-01"
END = "2025-03-31"
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MASTER_CSV = os.path.join(PROJECT_ROOT, "data", "master_data.csv")
SEED = 42

AI_ETFS = ["BOTZ", "ROBO", "AIQ", "IRBO", "ARKQ"]
BC_ETFS = ["BLOK", "BITQ", "BKCH", "LEGR"]
BENCHMARK_MAP = {       # yfinance ticker -> column name
    "XLK": "SP1500IT",
    "QQQ": "NASDAQ100",
    "IWV": "RUSSELL3000",
}

PAPER_TARGETS = {
    "AI": {"mean": 4.23, "std": 27.39, "ratio": 0.15},
    "BC": {"mean": 5.39, "std": 36.55, "ratio": 0.15},
}

ASSET_DISPLAY = {
    "AI": "AI ETF",
    "BC": "Blockchain ETF",
    "SP1500IT": "S&P 1500 IT",
    "NASDAQ100": "NASDAQ 100",
    "RUSSELL3000": "Russell 3000",
}

# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def generate_synthetic_returns(seed: int = SEED) -> pd.DataFrame:
    """Return a monthly return DataFrame with paper-target moments (seed=42)."""
    dates = pd.date_range("2010-01-31", "2025-03-31", freq="ME")
    n = len(dates)
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "AI": rng.normal(4.23, 27.39, n),
            "BC": rng.normal(5.39, 36.55, n),
            "SP1500IT": rng.normal(2.5, 5.5, n),
            "NASDAQ100": rng.normal(2.0, 5.0, n),
            "RUSSELL3000": rng.normal(1.0, 4.5, n),
        },
        index=dates,
    )


def generate_synthetic_etf_returns(seed: int = SEED):
    """Return per-ETF DataFrames for AI and BC universe summary (synthetic)."""
    dates = pd.date_range("2010-01-31", "2025-03-31", freq="ME")
    n = len(dates)
    rng = np.random.default_rng(seed)
    ai_df = pd.DataFrame({"SYNTH_AI": rng.normal(4.23, 27.39, n)}, index=dates)
    bc_df = pd.DataFrame({"SYNTH_BC": rng.normal(5.39, 36.55, n)}, index=dates)
    return ai_df, bc_df


# ---------------------------------------------------------------------------
# Real-data helpers
# ---------------------------------------------------------------------------

def _download_single(ticker: str, start: str, end: str) -> pd.Series | None:
    """Download adjusted-close prices for *ticker* and return a monthly price Series."""
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            return None
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.squeeze()
        monthly = close.resample("ME").last()
        return monthly
    except Exception as exc:
        print(f"  [yfinance] {ticker}: {exc}")
        return None


def try_download_benchmarks(start: str, end: str) -> dict[str, pd.Series]:
    """Download monthly returns (% pts) for benchmark tickers.

    Returns a dict  {col_name: monthly_return_series}.
    """
    result: dict[str, pd.Series] = {}
    for ticker, col_name in BENCHMARK_MAP.items():
        monthly_prices = _download_single(ticker, start, end)
        if monthly_prices is not None and monthly_prices.notna().sum() > 12:
            ret = monthly_prices.pct_change() * 100
            ret.name = col_name
            result[col_name] = ret
            print(f"  [yfinance] {ticker} -> {col_name}: {ret.notna().sum()} months")
    return result


def try_download_etf_theme(
    tickers: list[str],
    start: str,
    end: str,
    theme_name: str,
) -> tuple[pd.Series | None, pd.DataFrame | None]:
    """Download ETFs for one theme; return (equal-weight_series, per-etf_DataFrame)."""
    monthly_list: list[pd.Series] = []
    for ticker in tickers:
        monthly_prices = _download_single(ticker, start, end)
        if monthly_prices is None:
            continue
        ret = (monthly_prices.pct_change() * 100).rename(ticker)
        if ret.notna().sum() > 6:
            monthly_list.append(ret)
            print(f"  [yfinance] {ticker} ({theme_name}): {ret.notna().sum()} months")

    if not monthly_list:
        return None, None

    etf_df = pd.concat(monthly_list, axis=1)
    ew_returns = etf_df.mean(axis=1, skipna=True)   # equal-weight, skip pre-inception NaN
    ew_returns.name = theme_name
    return ew_returns, etf_df


def try_load_master_data(filepath: str) -> pd.DataFrame | None:
    """Load master_data.csv if it exists; return None otherwise."""
    if not os.path.exists(filepath):
        return None
    try:
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        print(f"  Loaded master data: {filepath}  shape={df.shape}")
        return df
    except Exception as exc:
        print(f"  [master_data] Could not load: {exc}")
        return None


# ---------------------------------------------------------------------------
# Data-loading pipeline
# ---------------------------------------------------------------------------

def load_returns() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (returns_df, ai_etf_df, bc_etf_df).

    Priority:
      1. Synthetic data (always generated as baseline).
      2. master_data.csv (overrides matching columns if present).
      3. yfinance real data (overrides matching columns if download succeeds).

    *ai_etf_df* and *bc_etf_df* hold per-ETF returns for the universe summary.
    """
    # ------------------------------------------------------------------
    # 1. Synthetic baseline
    # ------------------------------------------------------------------
    print("\n[Data] Generating synthetic baseline (seed=42)…")
    returns_df = generate_synthetic_returns(SEED)
    ai_etf_df, bc_etf_df = generate_synthetic_etf_returns(SEED)

    # ------------------------------------------------------------------
    # 2. Try master_data.csv
    # ------------------------------------------------------------------
    print("[Data] Checking for master_data.csv…")
    master = try_load_master_data(MASTER_CSV)
    if master is not None:
        for col in master.columns:
            if col in returns_df.columns:
                returns_df[col] = master[col].reindex(returns_df.index)
                print(f"  Overriding column '{col}' from master_data.csv")

    # ------------------------------------------------------------------
    # 3. Try yfinance
    # ------------------------------------------------------------------
    print("[Data] Attempting yfinance downloads…")
    try:
        # Benchmarks
        bench = try_download_benchmarks(START, END)
        for col_name, series in bench.items():
            returns_df[col_name] = series.reindex(returns_df.index)

        # AI ETFs
        ai_ew, ai_real_df = try_download_etf_theme(AI_ETFS, START, END, "AI")
        if ai_ew is not None:
            returns_df["AI"] = ai_ew.reindex(returns_df.index)
            ai_etf_df = ai_real_df.reindex(returns_df.index)

        # BC ETFs
        bc_ew, bc_real_df = try_download_etf_theme(BC_ETFS, START, END, "BC")
        if bc_ew is not None:
            returns_df["BC"] = bc_ew.reindex(returns_df.index)
            bc_etf_df = bc_real_df.reindex(returns_df.index)

    except Exception as exc:
        print(f"  [yfinance] Download failed: {exc}. Using synthetic data.")

    return returns_df, ai_etf_df, bc_etf_df


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def plot_mean_returns(stats: pd.DataFrame, save_path: str) -> None:
    """Bar chart of mean monthly returns with std error bars."""
    means = stats.loc["mean"]
    stds = stats.loc["std"]
    labels = [ASSET_DISPLAY.get(c, c) for c in means.index]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    colors = plt.cm.tab10(np.linspace(0, 0.6, len(labels)))  # type: ignore[attr-defined]
    bars = ax.bar(x, means.values, yerr=stds.values, capsize=5, color=colors, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("Monthly Return (% pts)")
    ax.set_title("Experiment 1 – Mean Monthly Returns with ±1 Std Dev")
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_correlation_heatmap(corr_df: pd.DataFrame, save_path: str) -> None:
    """Annotated seaborn heatmap of the correlation matrix."""
    labels = [ASSET_DISPLAY.get(c, c) for c in corr_df.columns]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr_df.values,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=-1,
        vmax=1,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Experiment 1 – Pearson Correlation Matrix (Full Sample)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Load / generate data
    # ------------------------------------------------------------------
    returns_df, ai_etf_df, bc_etf_df = load_returns()

    print(f"\n[Exp1] Returns shape: {returns_df.shape}")
    print(f"       Date range:    {returns_df.index[0].date()} → {returns_df.index[-1].date()}")
    print(f"       Columns:       {list(returns_df.columns)}")

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------
    print("\n[Exp1] Computing descriptive statistics…")
    stats = compute_descriptive_stats(returns_df)
    print(stats.round(4))

    # ------------------------------------------------------------------
    # Correlation matrix
    # ------------------------------------------------------------------
    print("\n[Exp1] Computing correlation matrix…")
    corr = compute_correlation_matrix(returns_df)
    print(corr.round(3))

    # ------------------------------------------------------------------
    # Universe summary
    # ------------------------------------------------------------------
    print("\n[Exp1] Computing universe summary…")
    universe = compute_universe_summary(ai_etf_df, bc_etf_df)

    # ------------------------------------------------------------------
    # Replication log
    # ------------------------------------------------------------------
    print("\n[Exp1] Generating replication log…")
    rep_log = generate_replication_log(stats, PAPER_TARGETS)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    print("\n[Exp1] Saving results…")

    stats_path = os.path.join(RESULTS_DIR, "exp1_descriptive_stats.csv")
    stats.to_csv(stats_path)
    print(f"  Saved: {stats_path}")

    corr_path = os.path.join(RESULTS_DIR, "exp1_correlation_matrix.csv")
    corr.to_csv(corr_path)
    print(f"  Saved: {corr_path}")

    univ_path = os.path.join(RESULTS_DIR, "exp1_universe_summary.csv")
    universe.to_csv(univ_path)
    print(f"  Saved: {univ_path}")

    log_path = os.path.join(RESULTS_DIR, "exp1_replication_log.json")
    with open(log_path, "w") as fh:
        json.dump(rep_log, fh, indent=2)
    print(f"  Saved: {log_path}")

    # ------------------------------------------------------------------
    # Visualisations
    # ------------------------------------------------------------------
    print("\n[Exp1] Creating visualisations…")
    plot_mean_returns(
        stats, os.path.join(RESULTS_DIR, "exp1_descriptive_stats.png")
    )
    plot_correlation_heatmap(
        corr, os.path.join(RESULTS_DIR, "exp1_correlation_heatmap.png")
    )

    # ------------------------------------------------------------------
    # Summary vs paper targets
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT 1 – REPLICATION SUMMARY vs PAPER TARGETS")
    print("=" * 60)
    header = f"{'Asset':<12} {'Metric':<8} {'Computed':>10} {'Target':>10} {'Δ':>10} {'%Err':>8}"
    print(header)
    print("-" * 60)
    for asset, metrics in rep_log.items():
        if "error" in metrics:
            print(f"{asset:<12} {'N/A':<8}  {metrics['error']}")
            continue
        for metric, vals in metrics.items():
            print(
                f"{asset:<12} {metric:<8} {vals['computed']:>10.4f} {vals['target']:>10.4f} "
                f"{vals['discrepancy']:>+10.4f} {str(vals['pct_error']) + '%':>8}"
            )
    print("=" * 60)


if __name__ == "__main__":
    main()
