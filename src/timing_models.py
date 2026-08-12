import numpy as np
import pandas as pd
import statsmodels.api as sm

# Custom Treynor-Mazuy implementation — Context7 found no library equivalent


def run_unconditional_treynor_mazuy(
    excess_returns: pd.Series,
    mkt_rf: pd.Series,
    asset_name: str = "Asset",
) -> dict:
    """Estimate unconditional Treynor-Mazuy model.

    Ri - Rf = alpha + beta1*Mkt-RF + beta2*(Mkt-RF)^2 + e

    alpha = selectivity, beta2 = market timing coefficient.
    Paper targets:
        AI: alpha ~0.74, beta2 ~0.03
        BC: alpha ~1.38, beta2 ~0.04

    Returns dict with alpha, beta1, beta2, t_stats, p_values, adj_r2, n_obs.
    """
    common_idx = excess_returns.index.intersection(mkt_rf.index)
    y = excess_returns.loc[common_idx]
    mkt = mkt_rf.loc[common_idx]

    X = pd.DataFrame(
        {"Mkt-RF": mkt, "Mkt-RF_sq": mkt ** 2},
        index=common_idx,
    )
    X = sm.add_constant(X)
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[mask], y.loc[mask]

    model = sm.OLS(y, X).fit()

    return {
        "asset": asset_name,
        "alpha": float(model.params["const"]),
        "beta1": float(model.params.get("Mkt-RF", np.nan)),
        "beta2": float(model.params.get("Mkt-RF_sq", np.nan)),
        "t_stats": model.tvalues.to_dict(),
        "p_values": model.pvalues.to_dict(),
        "adj_r2": float(model.rsquared_adj),
        "n_obs": int(model.nobs),
    }


def run_conditional_treynor_mazuy(
    excess_returns: pd.Series,
    mkt_rf: pd.Series,
    interaction_terms: pd.DataFrame,
    asset_name: str = "Asset",
) -> dict:
    """Estimate conditional Treynor-Mazuy model.

    Ri - Rf = alpha + beta1*Mkt-RF + delta'*z_dm*Mkt-RF + beta2*(Mkt-RF)^2 + e

    Note: NO Fama-French factors in Treynor-Mazuy per paper.
    Paper targets:
        AI: alpha ~2.87, beta2 ~-0.08
        BC: alpha ~0.87, beta2 ~0.08

    Returns dict with alpha, beta1, beta2, interaction_coefs, t_stats,
    p_values, adj_r2, n_obs.
    """
    common_idx = (
        excess_returns.index
        .intersection(mkt_rf.index)
        .intersection(interaction_terms.index)
    )
    y = excess_returns.loc[common_idx]
    mkt = mkt_rf.loc[common_idx]
    mkt_sq = (mkt ** 2).rename("Mkt-RF_sq")
    interactions = interaction_terms.loc[common_idx]

    X = pd.concat(
        [mkt.rename("Mkt-RF"), interactions, mkt_sq],
        axis=1,
    )
    X = sm.add_constant(X)
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[mask], y.loc[mask]

    model = sm.OLS(y, X).fit()

    interaction_coefs = {
        name: float(model.params.get(name, np.nan))
        for name in interactions.columns
    }

    return {
        "asset": asset_name,
        "alpha": float(model.params["const"]),
        "beta1": float(model.params.get("Mkt-RF", np.nan)),
        "beta2": float(model.params.get("Mkt-RF_sq", np.nan)),
        "interaction_coefs": interaction_coefs,
        "t_stats": model.tvalues.to_dict(),
        "p_values": model.pvalues.to_dict(),
        "adj_r2": float(model.rsquared_adj),
        "n_obs": int(model.nobs),
    }


def build_timing_table(results: dict) -> pd.DataFrame:
    """Build Table 8-style summary with alpha and beta2 for AI and BC,
    unconditional and conditional.

    Expects results = {model_type: {asset_name: result_dict}}.
    """
    rows = []
    for model_type, assets in results.items():
        for asset_name, res in assets.items():
            rows.append(
                {
                    "Model": model_type,
                    "Asset": asset_name,
                    "Alpha": res["alpha"],
                    "Alpha_t": res["t_stats"].get("const", np.nan),
                    "Beta1": res["beta1"],
                    "Beta2_Timing": res["beta2"],
                    "Beta2_t": res["t_stats"].get("Mkt-RF_sq", np.nan),
                    "Adj_R2": res["adj_r2"],
                    "N_obs": res["n_obs"],
                }
            )
    return pd.DataFrame(rows).set_index(["Model", "Asset"])


def assess_timing_significance(results: dict, alpha_level: float = 0.10) -> dict:
    """Assess statistical significance of timing (beta2) and selectivity (alpha).

    Expects results = {model_type: {asset_name: result_dict}}.
    Returns dict with significance flags.
    """
    flags: dict = {}
    for model_type, assets in results.items():
        flags[model_type] = {}
        for asset_name, res in assets.items():
            p_alpha = res["p_values"].get("const", 1.0)
            p_beta2 = res["p_values"].get("Mkt-RF_sq", 1.0)
            flags[model_type][asset_name] = {
                "alpha_significant": bool(p_alpha < alpha_level),
                "timing_significant": bool(p_beta2 < alpha_level),
                "positive_timing": bool(res["beta2"] > 0),
                "alpha_p_value": float(p_alpha),
                "beta2_p_value": float(p_beta2),
            }
    return flags
