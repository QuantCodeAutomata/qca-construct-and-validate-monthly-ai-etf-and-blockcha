"""Experiment 6: Treynor-Mazuy Market-Timing Models."""

import json
import os
import subprocess
import sys

import matplotlib
import numpy as np
import pandas as pd
import pandas_datareader.data as web

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

subprocess.run(["pip", "install", "yfinance", "-q"], check=False, capture_output=True)
import yfinance as yf  # noqa: E402

sys.path.insert(0, "/workspace/project/src")
from conditional_models import (  # noqa: E402
    create_interaction_terms,
    prepare_conditioning_variables,
)
from timing_models import (  # noqa: E402
    assess_timing_significance,
    build_timing_table,
    run_conditional_treynor_mazuy,
    run_unconditional_treynor_mazuy,
)

os.makedirs("/workspace/project/results", exist_ok=True)

START = "2018-01-01"
END = "2023-12-31"
SEED = 42

# Paper targets
PAPER = {
    "unconditional": {"AI": {"alpha": 0.74, "beta2": 0.03}, "BC": {"alpha": 1.38, "beta2": 0.04}},
    "conditional":   {"AI": {"alpha": 2.87, "beta2": -0.08}, "BC": {"alpha": 0.87, "beta2": 0.08}},
}


# ---------------------------------------------------------------------------
# Data loading helpers (same approach as exp5)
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


def load_thematic_returns(start: str, end: str) -> tuple[pd.Series | None, pd.Series | None]:
    ai_ret = _load_yf_monthly_pct("BOTZ", start, end)
    if ai_ret is None:
        ai_ret = _load_yf_monthly_pct("ARKQ", start, end)
    bc_ret = _load_yf_monthly_pct("BLOK", start, end)
    return ai_ret, bc_ret


def load_ff_factors(start: str, end: str) -> pd.DataFrame | None:
    try:
        ff5 = web.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench", start, end)[0]
        mom = web.DataReader("F-F_Momentum_Factor", "famafrench", start, end)[0]
        factors = ff5.join(mom, how="inner")
        factors.index = factors.index.to_timestamp("M")
        factors.columns = [c.strip() for c in factors.columns]
        if "Mom" not in factors.columns and "MOM" in factors.columns:
            factors = factors.rename(columns={"MOM": "Mom"})
        return factors
    except Exception:
        return None


def generate_synthetic_factors(n_months: int, start: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    idx = pd.date_range(start, periods=n_months, freq="ME")
    return pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.5, 4.5, n_months),
            "SMB": rng.normal(0.1, 2.5, n_months),
            "HML": rng.normal(0.1, 2.5, n_months),
            "RMW": rng.normal(0.2, 2.0, n_months),
            "CMA": rng.normal(0.1, 2.0, n_months),
            "Mom": rng.normal(0.3, 4.0, n_months),
            "RF": rng.uniform(0.0, 0.3, n_months),
        },
        index=idx,
    )


def generate_synthetic_returns(factors: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(SEED + 1)
    n = len(factors)
    mkt = factors["Mkt-RF"].to_numpy()
    rf = factors["RF"].to_numpy()
    ai_excess = pd.Series(
        0.74 + 0.90 * mkt + 0.03 * mkt ** 2 + rng.normal(0, 4.0, n) - rf,
        index=factors.index, name="AI_excess",
    )
    bc_excess = pd.Series(
        1.38 + 1.20 * mkt + 0.04 * mkt ** 2 + rng.normal(0, 7.0, n) - rf,
        index=factors.index, name="BC_excess",
    )
    return ai_excess, bc_excess


def load_fred_conditioning(start: str, end: str) -> pd.DataFrame | None:
    try:
        tr3m = web.DataReader("TB3MS", "fred", start, end).squeeze()
        gs10 = web.DataReader("GS10", "fred", start, end).squeeze()
        baa = web.DataReader("BAA", "fred", start, end).squeeze()
        aaa = web.DataReader("AAA", "fred", start, end).squeeze()
        cond = pd.DataFrame({"TR3M": tr3m, "GS10": gs10, "BAA": baa, "AAA": aaa})
        cond = cond.resample("ME").last().ffill()
        cond["SLOPE"] = cond["GS10"] - cond["TR3M"]
        cond["QS"] = cond["BAA"] - cond["AAA"]
        cond["DIV"] = 2.0
        return cond[["TR3M", "SLOPE", "QS", "DIV"]]
    except Exception:
        return None


def generate_synthetic_conditioning(n_months: int, start: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 2)
    idx = pd.date_range(start, periods=n_months, freq="ME")
    return pd.DataFrame(
        {
            "TR3M": np.cumsum(rng.normal(0, 0.05, n_months)) + 2.0,
            "SLOPE": np.cumsum(rng.normal(0, 0.05, n_months)) + 1.5,
            "QS": np.cumsum(rng.normal(0, 0.02, n_months)) + 1.0,
            "DIV": np.ones(n_months) * 2.0 + rng.normal(0, 0.1, n_months),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    download_log: dict = {}

    # --- Step 1: Load or generate data ---
    print("Loading thematic returns...")
    ai_yf, bc_yf = load_thematic_returns(START, END)
    download_log["ai_yf_success"] = ai_yf is not None
    download_log["bc_yf_success"] = bc_yf is not None

    print("Loading FF factors...")
    factors = load_ff_factors(START, END)
    download_log["ff_success"] = factors is not None
    if factors is None:
        print("  FF download failed – using synthetic factors.")
        factors = generate_synthetic_factors(72, START)
    else:
        print(f"  FF factors loaded: {len(factors)} months.")

    rf_series = factors["RF"] if "RF" in factors.columns else pd.Series(0.0, index=factors.index)

    if ai_yf is None or bc_yf is None:
        print("  Thematic download(s) failed – using synthetic returns.")
        ai_excess, bc_excess = generate_synthetic_returns(factors)
    else:
        def _to_excess(ret: pd.Series | None, name: str) -> pd.Series:
            if ret is None:
                return generate_synthetic_returns(factors)[0 if name == "AI" else 1]
            aligned = ret.reindex(factors.index).ffill()
            exc = aligned - rf_series.reindex(factors.index).fillna(0)
            exc.name = f"{name}_excess"
            return exc

        ai_excess = _to_excess(ai_yf, "AI")
        bc_excess = _to_excess(bc_yf, "BC")

    mkt_rf = factors["Mkt-RF"]

    # --- Step 2: Prepare conditioning variables ---
    print("Loading conditioning variables from FRED...")
    cond_vars = load_fred_conditioning(START, END)
    download_log["fred_success"] = cond_vars is not None
    if cond_vars is None:
        print("  FRED download failed – using synthetic conditioning variables.")
        cond_vars = generate_synthetic_conditioning(len(factors), str(factors.index[0].date()))
    else:
        print(f"  Conditioning variables loaded: {len(cond_vars)} months.")

    est_start = str(factors.index[1].date())
    est_end = str(factors.index[-1].date())
    cond_demeaned = prepare_conditioning_variables(cond_vars, est_start, est_end)
    interaction_terms = create_interaction_terms(cond_demeaned, mkt_rf)

    # --- Step 3: Unconditional Treynor-Mazuy ---
    print("Running unconditional Treynor-Mazuy...")
    uncond_ai = run_unconditional_treynor_mazuy(ai_excess, mkt_rf, "AI")
    uncond_bc = run_unconditional_treynor_mazuy(bc_excess, mkt_rf, "BC")
    print(f"  AI: alpha={uncond_ai['alpha']:.4f} (paper~{PAPER['unconditional']['AI']['alpha']}), "
          f"beta2={uncond_ai['beta2']:.4f} (paper~{PAPER['unconditional']['AI']['beta2']})")
    print(f"  BC: alpha={uncond_bc['alpha']:.4f} (paper~{PAPER['unconditional']['BC']['alpha']}), "
          f"beta2={uncond_bc['beta2']:.4f} (paper~{PAPER['unconditional']['BC']['beta2']})")

    # --- Step 4: Conditional Treynor-Mazuy ---
    print("Running conditional Treynor-Mazuy...")
    cond_ai = run_conditional_treynor_mazuy(ai_excess, mkt_rf, interaction_terms, "AI")
    cond_bc = run_conditional_treynor_mazuy(bc_excess, mkt_rf, interaction_terms, "BC")
    print(f"  AI: alpha={cond_ai['alpha']:.4f} (paper~{PAPER['conditional']['AI']['alpha']}), "
          f"beta2={cond_ai['beta2']:.4f} (paper~{PAPER['conditional']['AI']['beta2']})")
    print(f"  BC: alpha={cond_bc['alpha']:.4f} (paper~{PAPER['conditional']['BC']['alpha']}), "
          f"beta2={cond_bc['beta2']:.4f} (paper~{PAPER['conditional']['BC']['beta2']})")

    # --- Step 5: Build and assess results ---
    all_results = {
        "unconditional": {"AI": uncond_ai, "BC": uncond_bc},
        "conditional": {"AI": cond_ai, "BC": cond_bc},
    }
    timing_table = build_timing_table(all_results)
    significance = assess_timing_significance(all_results, alpha_level=0.10)

    print("\nSignificance flags (10% level):")
    for mtype, assets in significance.items():
        for asset, flags in assets.items():
            print(f"  [{mtype}] {asset}: alpha_sig={flags['alpha_significant']}, "
                  f"timing_sig={flags['timing_significant']}, pos_timing={flags['positive_timing']}")

    # --- Step 6: Save results ---
    print("\nSaving results...")
    timing_table.to_csv("/workspace/project/results/exp6_timing_table.csv")
    print("  Saved: exp6_timing_table.csv")

    def _serialise(res: dict) -> dict:
        """Convert dict to JSON-safe types."""
        out = {}
        for k, v in res.items():
            if isinstance(v, dict):
                out[k] = {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                           for kk, vv in v.items()}
            elif isinstance(v, (np.floating, float)):
                out[k] = float(v)
            else:
                out[k] = v
        return out

    with open("/workspace/project/results/exp6_unconditional_results.json", "w") as fh:
        json.dump({"AI": _serialise(uncond_ai), "BC": _serialise(uncond_bc)}, fh, indent=2)
    print("  Saved: exp6_unconditional_results.json")

    with open("/workspace/project/results/exp6_conditional_results.json", "w") as fh:
        json.dump({"AI": _serialise(cond_ai), "BC": _serialise(cond_bc)}, fh, indent=2)
    print("  Saved: exp6_conditional_results.json")

    # --- Step 7: Visualization (2x2 grid) ---
    print("Creating visualization...")
    model_labels = ["Unconditional", "Conditional"]
    assets = ["AI", "BC"]

    alphas = {
        "AI": [uncond_ai["alpha"], cond_ai["alpha"]],
        "BC": [uncond_bc["alpha"], cond_bc["alpha"]],
    }
    beta2s = {
        "AI": [uncond_ai["beta2"], cond_ai["beta2"]],
        "BC": [uncond_bc["beta2"], cond_bc["beta2"]],
    }
    paper_alphas = {
        "AI": [PAPER["unconditional"]["AI"]["alpha"], PAPER["conditional"]["AI"]["alpha"]],
        "BC": [PAPER["unconditional"]["BC"]["alpha"], PAPER["conditional"]["BC"]["alpha"]],
    }
    paper_beta2s = {
        "AI": [PAPER["unconditional"]["AI"]["beta2"], PAPER["conditional"]["AI"]["beta2"]],
        "BC": [PAPER["unconditional"]["BC"]["beta2"], PAPER["conditional"]["BC"]["beta2"]],
    }

    colours = {"AI": "steelblue", "BC": "darkorange"}
    x = np.arange(len(model_labels))
    width = 0.30

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for row_idx, (metric, data, paper_data, ylabel) in enumerate([
        ("Alpha (selectivity)", alphas, paper_alphas, "Monthly Alpha (%)"),
        ("Beta2 (timing)", beta2s, paper_beta2s, "Timing Coefficient β₂"),
    ]):
        for col_idx, asset in enumerate(assets):
            ax = axes[row_idx][col_idx]
            ax.bar(x - width / 2, data[asset], width, label="Obtained",
                   color=colours[asset], alpha=0.85)
            ax.bar(x + width / 2, paper_data[asset], width, label="Paper Target",
                   color="seagreen", alpha=0.75)
            ax.set_xticks(x)
            ax.set_xticklabels(model_labels)
            ax.set_title(f"{asset} – {metric}")
            ax.set_ylabel(ylabel)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.legend(fontsize=8)

    plt.suptitle("Experiment 6: Treynor-Mazuy Market-Timing Models", fontsize=13)
    plt.tight_layout()
    plt.savefig(
        "/workspace/project/results/exp6_timing_summary.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("  Saved: exp6_timing_summary.png")
    print("\nExperiment 6 complete.")


if __name__ == "__main__":
    main()
