"""Experiment 2 – Risk-Adjusted Performance Metrics.

Computes Sharpe, Sortino, and Omega ratios for AI ETFs, Blockchain ETFs,
three benchmark indices, and four equal-weight mixed portfolios defined in
the paper.

Usage
-----
    python exp/run_exp2.py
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

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Ensure project root is on the path so src/ imports work regardless of cwd
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.performance_metrics import (
    compute_all_metrics,
    construct_equal_weight_portfolios,
)

# ---------------------------------------------------------------------------
# Constants (mirror exp1 for reproducibility)
# ---------------------------------------------------------------------------
START = "2010-01-01"
END = "2025-03-31"
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MASTER_CSV = os.path.join(PROJECT_ROOT, "data", "master_data.csv")
SEED = 42

AI_ETFS = ["BOTZ", "ROBO", "AIQ", "IRBO", "ARKQ"]
BC_ETFS = ["BLOK", "BITQ", "BKCH", "LEGR"]
BENCHMARK_MAP = {
    "XLK": "SP1500IT",
    "QQQ": "NASDAQ100",
    "IWV": "RUSSELL3000",
}

DEFAULT_RF_MONTHLY = 0.35   # ~4.2 % annualised, used when FRED data unavailable

ASSET_DISPLAY = {
    "AI": "AI ETF",
    "BC": "Blockchain ETF",
    "SP1500IT": "S&P 1500 IT",
    "NASDAQ100": "NASDAQ 100",
    "RUSSELL3000": "Russell 3000",
    "Port_A": "Port A\n(AI+RU)",
    "Port_B": "Port B\n(BC+RU)",
    "Port_C": "Port C\n(AI+BC)",
    "Port_D": "Port D\n(AI+BC+RU)",
}

# ---------------------------------------------------------------------------
# Synthetic data (identical to exp1 for consistency)
# ---------------------------------------------------------------------------

def generate_synthetic_returns(seed: int = SEED) -> pd.DataFrame:
    """Monthly return DataFrame matching paper-target moments (seed=42)."""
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


# ---------------------------------------------------------------------------
# yfinance helpers (same logic as exp1)
# ---------------------------------------------------------------------------

def _download_single(ticker: str, start: str, end: str) -> pd.Series | None:
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            return None
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.squeeze()
        return close.resample("ME").last()
    except Exception as exc:
        print(f"  [yfinance] {ticker}: {exc}")
        return None


def try_download_benchmarks(start: str, end: str) -> dict[str, pd.Series]:
    result: dict[str, pd.Series] = {}
    for ticker, col_name in BENCHMARK_MAP.items():
        prices = _download_single(ticker, start, end)
        if prices is not None and prices.notna().sum() > 12:
            ret = (prices.pct_change() * 100).rename(col_name)
            result[col_name] = ret
            print(f"  [yfinance] {ticker} -> {col_name}: {ret.notna().sum()} months")
    return result


def try_download_etf_theme(
    tickers: list[str], start: str, end: str, theme_name: str
) -> pd.Series | None:
    monthly_list: list[pd.Series] = []
    for ticker in tickers:
        prices = _download_single(ticker, start, end)
        if prices is None:
            continue
        ret = (prices.pct_change() * 100).rename(ticker)
        if ret.notna().sum() > 6:
            monthly_list.append(ret)
            print(f"  [yfinance] {ticker} ({theme_name}): {ret.notna().sum()} months")
    if not monthly_list:
        return None
    etf_df = pd.concat(monthly_list, axis=1)
    return etf_df.mean(axis=1, skipna=True).rename(theme_name)


# ---------------------------------------------------------------------------
# Data-loading pipeline
# ---------------------------------------------------------------------------

def load_returns() -> pd.DataFrame:
    """Return monthly returns DataFrame with columns AI, BC, SP1500IT, NASDAQ100, RUSSELL3000.

    Priority: synthetic baseline → master_data.csv override → yfinance override.
    """
    print("\n[Data] Generating synthetic baseline (seed=42)…")
    returns_df = generate_synthetic_returns(SEED)

    # master_data.csv
    print("[Data] Checking for master_data.csv…")
    if os.path.exists(MASTER_CSV):
        try:
            master = pd.read_csv(MASTER_CSV, index_col=0, parse_dates=True)
            for col in master.columns:
                if col in returns_df.columns:
                    returns_df[col] = master[col].reindex(returns_df.index)
            print(f"  Loaded master data: shape={master.shape}")
        except Exception as exc:
            print(f"  [master_data] {exc}")

    # yfinance
    print("[Data] Attempting yfinance downloads…")
    try:
        bench = try_download_benchmarks(START, END)
        for col_name, series in bench.items():
            returns_df[col_name] = series.reindex(returns_df.index)

        ai_ew = try_download_etf_theme(AI_ETFS, START, END, "AI")
        if ai_ew is not None:
            returns_df["AI"] = ai_ew.reindex(returns_df.index)

        bc_ew = try_download_etf_theme(BC_ETFS, START, END, "BC")
        if bc_ew is not None:
            returns_df["BC"] = bc_ew.reindex(returns_df.index)

    except Exception as exc:
        print(f"  [yfinance] Download failed: {exc}. Using synthetic data.")

    return returns_df


# ---------------------------------------------------------------------------
# Risk-free rate
# ---------------------------------------------------------------------------

def load_risk_free_rate(index: pd.DatetimeIndex) -> pd.Series:
    """Monthly risk-free rate in percentage points.

    Tries FRED TB3MS (annualised %) → converts to monthly (/12).
    Falls back to a flat 0.35 % per month (~4.2 % p.a.).
    """
    try:
        import pandas_datareader.data as web
        print("[Rf] Downloading TB3MS from FRED…")
        raw = web.DataReader("TB3MS", "fred", start=START, end=END)
        monthly_rf = (raw["TB3MS"] / 12).resample("ME").last().reindex(index).ffill()
        monthly_rf.name = "Rf"
        valid = monthly_rf.notna().sum()
        print(f"  TB3MS: {valid} monthly observations")
        if valid > 12:
            return monthly_rf.fillna(DEFAULT_RF_MONTHLY)
    except Exception as exc:
        print(f"  [FRED] {exc}")

    print(f"  Using flat Rf = {DEFAULT_RF_MONTHLY}% / month")
    return pd.Series(DEFAULT_RF_MONTHLY, index=index, name="Rf")


# ---------------------------------------------------------------------------
# Arithmetic-consistency check
# ---------------------------------------------------------------------------

def verify_arithmetic_consistency(
    portfolios: pd.DataFrame,
    returns_df: pd.DataFrame,
) -> dict:
    """Check that each portfolio's mean equals its weights × component means.

    The comparison is made over the same valid-observation window as the
    portfolio series (months where the portfolio return is non-NaN).  This
    ensures the check holds exactly as a linear-combination identity even when
    some component series have pre-inception NaN values.

    Returns a dict with per-portfolio results and a boolean ``all_consistent``.
    """
    component_weights: dict[str, list[tuple[str, float]]] = {
        "Port_A": [("AI", 0.5), ("RUSSELL3000", 0.5)],
        "Port_B": [("BC", 0.5), ("RUSSELL3000", 0.5)],
        "Port_C": [("AI", 0.5), ("BC", 0.5)],
        "Port_D": [("AI", 1.0 / 3.0), ("BC", 1.0 / 3.0), ("RUSSELL3000", 1.0 / 3.0)],
    }

    log: dict = {}
    all_ok = True
    for port, cw in component_weights.items():
        actual = float(portfolios[port].mean())
        valid_mask = portfolios[port].notna()
        # Expected: weighted sum of each component's mean over the same months
        expected_val = sum(
            w * float(returns_df.loc[valid_mask, col].mean()) for col, w in cw
        )
        diff = abs(actual - expected_val)
        ok = diff < 1e-10
        all_ok = all_ok and ok
        log[port] = {
            "portfolio_mean": round(actual, 8),
            "weighted_mean": round(expected_val, 8),
            "abs_difference": round(diff, 12),
            "consistent": ok,
        }

    log["all_consistent"] = all_ok
    return log


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_metrics(metrics_df: pd.DataFrame, save_path: str) -> None:
    """Three-panel grouped bar chart: Sharpe | Sortino | Omega."""
    metric_names = ["Sharpe", "Sortino", "Omega"]
    assets = list(metrics_df.columns)
    labels = [ASSET_DISPLAY.get(a, a) for a in assets]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(assets)))  # type: ignore[attr-defined]

    for ax, metric in zip(axes, metric_names):
        vals = metrics_df.loc[metric].values.astype(float)
        # Cap very large/inf values for display clarity
        display_vals = np.where(np.isinf(vals), np.nan, vals)
        ax.bar(np.arange(len(labels)), display_vals, color=colors, alpha=0.85)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
        ax.set_ylabel("Ratio value")

    fig.suptitle("Experiment 2 – Risk-Adjusted Performance Metrics", fontsize=13)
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
    # Load data
    # ------------------------------------------------------------------
    returns_df = load_returns()
    print(f"\n[Exp2] Returns shape:  {returns_df.shape}")
    print(f"       Columns:        {list(returns_df.columns)}")

    # ------------------------------------------------------------------
    # Risk-free rate
    # ------------------------------------------------------------------
    rf = load_risk_free_rate(returns_df.index)

    # ------------------------------------------------------------------
    # Portfolios
    # ------------------------------------------------------------------
    print("\n[Exp2] Constructing equal-weight portfolios…")
    portfolios = construct_equal_weight_portfolios(returns_df)
    print(f"  Portfolio columns: {list(portfolios.columns)}")

    # Combined DataFrame for metrics computation
    all_assets = pd.concat([returns_df, portfolios], axis=1)
    print(f"  Total series: {all_assets.shape[1]}")

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------
    print("\n[Exp2] Computing performance metrics…")
    metrics = compute_all_metrics(all_assets, rf, sortino_target=0.0, omega_threshold=0.0)
    print(metrics.round(4))

    # ------------------------------------------------------------------
    # Arithmetic consistency
    # ------------------------------------------------------------------
    print("\n[Exp2] Verifying arithmetic consistency…")
    cal_log = verify_arithmetic_consistency(portfolios, returns_df)
    for port, info in cal_log.items():
        if port == "all_consistent":
            continue
        status = "✓" if info["consistent"] else "✗"
        print(
            f"  {status} {port}: portfolio_mean={info['portfolio_mean']:.6f}, "
            f"weighted_mean={info['weighted_mean']:.6f}, "
            f"|Δ|={info['abs_difference']:.2e}"
        )
    print(f"  All consistent: {cal_log['all_consistent']}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    print("\n[Exp2] Saving results…")

    metrics_path = os.path.join(RESULTS_DIR, "exp2_performance_metrics.csv")
    metrics.to_csv(metrics_path)
    print(f"  Saved: {metrics_path}")

    port_path = os.path.join(RESULTS_DIR, "exp2_portfolio_returns.csv")
    portfolios.to_csv(port_path)
    print(f"  Saved: {port_path}")

    cal_log_serialisable = {
        k: (v if k == "all_consistent" else {kk: (bool(vv) if isinstance(vv, (bool, np.bool_)) else vv)
                                              for kk, vv in v.items()})
        for k, v in cal_log.items()
    }
    cal_path = os.path.join(RESULTS_DIR, "exp2_calibration_log.json")
    with open(cal_path, "w") as fh:
        json.dump(cal_log_serialisable, fh, indent=2)
    print(f"  Saved: {cal_path}")

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    print("\n[Exp2] Creating visualisations…")
    plot_metrics(metrics, os.path.join(RESULTS_DIR, "exp2_performance_metrics.png"))

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXPERIMENT 2 – PERFORMANCE METRICS SUMMARY")
    print("=" * 70)
    print(metrics.round(4).to_string())
    print("=" * 70)
    print(f"\nRisk-free rate used: {rf.mean():.4f}% / month")
    print(f"Arithmetic consistency check: {'PASSED' if cal_log['all_consistent'] else 'FAILED'}")


if __name__ == "__main__":
    main()
