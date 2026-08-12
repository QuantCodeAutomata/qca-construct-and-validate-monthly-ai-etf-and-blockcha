"""Experiment 7: VaR and CVaR Downside Risk Analysis."""

import os
import subprocess
import sys

import matplotlib
import numpy as np
import pandas as pd
import pandas_datareader.data as web

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

subprocess.run(["pip", "install", "yfinance", "-q"], check=False, capture_output=True)
import yfinance as yf  # noqa: E402

sys.path.insert(0, "/workspace/project/src")
from tail_risk import (  # noqa: E402
    compute_tail_risk_table,
    validate_var_cvar_relationship,
)

os.makedirs("/workspace/project/results", exist_ok=True)

START = "2018-01-01"
END = "2023-12-31"
SEED = 42
CONFIDENCE = 0.95

# yfinance ticker proxies
TICKERS = {
    "AI": ["BOTZ", "ARKQ"],
    "BC": ["BLOK"],
    "SP1500_IT": ["IYW"],          # iShares U.S. Technology ETF ~ SP1500 IT
    "NASDAQ_TECH": ["QQQ"],        # NASDAQ-100 technology proxy
    "RUSSELL3000": ["IWV"],        # iShares Russell 3000 ETF
}

# Paper targets (historical, 95% confidence)
PAPER_VAR = {"AI": -7.34, "BC": -11.64, "SP1500_IT": -8.15,
             "NASDAQ_TECH": -7.54, "RUSSELL3000": -8.68}
PAPER_CVAR = {"AI": -9.31, "BC": -15.64, "SP1500_IT": -9.25,
              "NASDAQ_TECH": -9.12, "RUSSELL3000": -11.21}


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_yf_monthly_pct(ticker: str, start: str, end: str) -> pd.Series | None:
    try:
        df = yf.download(ticker, start=start, end=end, interval="1mo",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 12:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        ret = close.pct_change().dropna() * 100.0
        ret.index = ret.index.to_period("M").to_timestamp("M")
        ret.name = ticker
        return ret
    except Exception:
        return None


def load_returns(start: str, end: str) -> dict[str, pd.Series]:
    """Try yfinance for each asset; fall back to synthetic if download fails."""
    returns: dict[str, pd.Series] = {}
    for asset, syms in TICKERS.items():
        for sym in syms:
            ret = _load_yf_monthly_pct(sym, start, end)
            if ret is not None:
                returns[asset] = ret
                print(f"  {asset}: loaded {sym} ({len(ret)} months).")
                break
        if asset not in returns:
            print(f"  {asset}: download failed, will use synthetic.")
    return returns


def generate_synthetic_returns(
    n_months: int,
    start: str,
) -> dict[str, pd.Series]:
    """Synthetic monthly returns with VaR/CVaR magnitudes matching paper ordering.

    BC most risky, then SP1500_IT / Russell3000, then AI / NASDAQ_TECH.
    Values will not exactly match paper targets with synthetic data.
    """
    rng = np.random.default_rng(SEED)
    idx = pd.date_range(start, periods=n_months, freq="ME")

    # Parameters tuned so that 5th-pct VaR is roughly in the right ballpark
    params = {
        "AI":          {"mu": 0.80, "sigma": 4.50},
        "BC":          {"mu": 0.60, "sigma": 7.20},
        "SP1500_IT":   {"mu": 0.70, "sigma": 5.00},
        "NASDAQ_TECH": {"mu": 0.75, "sigma": 4.60},
        "RUSSELL3000": {"mu": 0.55, "sigma": 5.30},
    }
    return {
        name: pd.Series(rng.normal(p["mu"], p["sigma"], n_months), index=idx, name=name)
        for name, p in params.items()
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Step 1: Load returns ---
    print("Loading asset returns...")
    loaded = load_returns(START, END)

    # Build common index from any loaded series, else generate
    if loaded:
        ref_idx = next(iter(loaded.values())).index
        n_months = len(ref_idx)
        start_str = str(ref_idx[0].date())
    else:
        n_months = 72
        start_str = START

    synthetic = generate_synthetic_returns(n_months, start_str)

    returns_dict: dict[str, pd.Series] = {}
    for asset in TICKERS:
        if asset in loaded:
            returns_dict[asset] = loaded[asset]
        else:
            returns_dict[asset] = synthetic[asset]

    # Align all series on common index
    returns_df = pd.DataFrame(returns_dict).dropna()
    print(f"  Returns matrix: {returns_df.shape[0]} months x {returns_df.shape[1]} assets.")

    # --- Step 2: Load portfolio returns from earlier experiments if available ---
    portfolio_dfs: dict[str, pd.DataFrame] = {}
    for exp_id in ["exp2", "exp3"]:
        path = f"/workspace/project/results/{exp_id}_portfolio_returns.csv"
        if os.path.exists(path):
            try:
                pf = pd.read_csv(path, index_col=0, parse_dates=True)
                portfolio_dfs[exp_id] = pf
                print(f"  Loaded portfolio returns from {path}.")
            except Exception as exc:
                print(f"  Could not load {path}: {exc}")
        else:
            print(f"  {path} not found – skipping portfolio tail risk for {exp_id}.")

    # --- Step 3: Historical VaR and CVaR ---
    print("Computing historical VaR and CVaR...")
    hist_table = compute_tail_risk_table(returns_df, CONFIDENCE, method="historical")
    print(hist_table.to_string())

    # --- Step 4: Parametric VaR and CVaR ---
    print("Computing parametric VaR and CVaR...")
    param_table = compute_tail_risk_table(returns_df, CONFIDENCE, method="parametric")
    print(param_table.to_string())

    # --- Step 5: Compare relative rankings to paper ---
    print("\nPaper comparison (historical):")
    print(f"  {'Asset':<14} {'VaR_obtained':>14} {'VaR_paper':>10} {'CVaR_obtained':>14} {'CVaR_paper':>11}")
    for asset in returns_df.columns:
        v_obt = hist_table.loc["VaR", asset]
        c_obt = hist_table.loc["CVaR", asset]
        v_pap = PAPER_VAR.get(asset, float("nan"))
        c_pap = PAPER_CVAR.get(asset, float("nan"))
        print(f"  {asset:<14} {v_obt:>14.4f} {v_pap:>10.2f} {c_obt:>14.4f} {c_pap:>11.2f}")

    # --- Step 6: Validate VaR-CVaR relationships and flag inconsistencies ---
    print("\nVaR ≤ CVaR validation:")
    inconsistencies: list[str] = []
    for asset in returns_df.columns:
        var_v = hist_table.loc["VaR", asset]
        cvar_v = hist_table.loc["CVaR", asset]
        valid = validate_var_cvar_relationship(var_v, cvar_v)
        if not valid:
            inconsistencies.append(asset)
            print(f"  WARNING: {asset} CVaR ({cvar_v:.4f}) > VaR ({var_v:.4f}) – unexpected!")
        else:
            print(f"  {asset}: VaR={var_v:.4f}, CVaR={cvar_v:.4f} ✓")

    # Benchmark comparison: flag if any benchmark VaR is larger than thematic VaR
    benchmarks = ["SP1500_IT", "NASDAQ_TECH", "RUSSELL3000"]
    thematics = ["AI", "BC"]
    print("\nBenchmark vs thematic comparison:")
    for bm in benchmarks:
        if bm not in hist_table.columns:
            continue
        bm_var = hist_table.loc["VaR", bm]
        for th in thematics:
            if th not in hist_table.columns:
                continue
            th_var = hist_table.loc["VaR", th]
            if bm_var < th_var:   # bm_var more negative means larger loss
                print(f"  WARNING: {bm} VaR ({bm_var:.4f}) < {th} VaR ({th_var:.4f}) – "
                      f"{bm} appears riskier than {th}.")
            else:
                print(f"  OK: {th} VaR ({th_var:.4f}) ≤ {bm} VaR ({bm_var:.4f}).")

    # --- Step 7: Save results ---
    print("\nSaving results...")
    hist_table.to_csv("/workspace/project/results/exp7_var_cvar_table.csv")
    print("  Saved: exp7_var_cvar_table.csv")

    # Method comparison table
    method_rows = []
    for method_label, tbl in [("historical", hist_table), ("parametric", param_table)]:
        for metric in ["VaR", "CVaR"]:
            row = {"method": method_label, "metric": metric}
            row.update(tbl.loc[metric].to_dict())
            method_rows.append(row)
    method_df = pd.DataFrame(method_rows).set_index(["method", "metric"])
    method_df.to_csv("/workspace/project/results/exp7_method_comparison.csv")
    print("  Saved: exp7_method_comparison.csv")

    # Portfolio tail risk (only if data were loaded)
    if portfolio_dfs:
        portfolio_rows = []
        for exp_id, pf in portfolio_dfs.items():
            pf_aligned = pf.dropna()
            pf_hist = compute_tail_risk_table(pf_aligned, CONFIDENCE, method="historical")
            pf_hist.index = [f"{exp_id}_{i}" for i in pf_hist.index]
            portfolio_rows.append(pf_hist)
        pd.concat(portfolio_rows).to_csv("/workspace/project/results/exp7_portfolio_tail_risk.csv")
        print("  Saved: exp7_portfolio_tail_risk.csv")
    else:
        # Save empty placeholder so the file always exists
        pd.DataFrame(columns=["note"]).assign(note=["No portfolio data loaded"]).to_csv(
            "/workspace/project/results/exp7_portfolio_tail_risk.csv", index=False
        )
        print("  Saved: exp7_portfolio_tail_risk.csv (empty – no exp2/exp3 data).")

    # --- Step 8: Visualizations ---
    print("Creating visualizations...")

    # --- 8a: Bar chart of VaR and CVaR ---
    asset_labels = list(returns_df.columns)
    x = np.arange(len(asset_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    var_vals = [hist_table.loc["VaR", a] for a in asset_labels]
    cvar_vals = [hist_table.loc["CVaR", a] for a in asset_labels]
    ax.bar(x - width / 2, var_vals, width, label="Historical VaR (95%)", color="steelblue", alpha=0.85)
    ax.bar(x + width / 2, cvar_vals, width, label="Historical CVaR (95%)", color="firebrick", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(asset_labels, rotation=15, ha="right")
    ax.set_ylabel("Return (%)")
    ax.set_title("Experiment 7: Historical VaR and CVaR by Asset")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    plt.tight_layout()
    plt.savefig("/workspace/project/results/exp7_tail_risk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: exp7_tail_risk.png")

    # --- 8b: Return distribution histograms with VaR line ---
    n_assets = len(asset_labels)
    ncols = 3
    nrows = int(np.ceil(n_assets / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes_flat = axes.flatten() if n_assets > 1 else [axes]

    for i, asset in enumerate(asset_labels):
        ax = axes_flat[i]
        data = returns_df[asset].dropna()
        var_line = hist_table.loc["VaR", asset]
        cvar_line = hist_table.loc["CVaR", asset]
        sns.histplot(data, bins=25, kde=True, ax=ax, color="steelblue", alpha=0.6)
        ax.axvline(var_line, color="darkorange", linestyle="--", linewidth=1.5,
                   label=f"VaR={var_line:.2f}%")
        ax.axvline(cvar_line, color="firebrick", linestyle="-.", linewidth=1.5,
                   label=f"CVaR={cvar_line:.2f}%")
        ax.set_title(asset)
        ax.set_xlabel("Monthly Return (%)")
        ax.legend(fontsize=7)

    for j in range(n_assets, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.suptitle("Experiment 7: Return Distributions with VaR and CVaR", fontsize=13)
    plt.tight_layout()
    plt.savefig("/workspace/project/results/exp7_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: exp7_distributions.png")
    print("\nExperiment 7 complete.")


if __name__ == "__main__":
    main()
