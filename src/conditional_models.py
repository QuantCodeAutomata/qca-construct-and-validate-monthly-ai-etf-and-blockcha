import numpy as np
import pandas as pd
import statsmodels.api as sm

# Using statsmodels OLS — Context7 confirmed
# Custom conditioning variable transformation — Context7 found no library equivalent


def prepare_conditioning_variables(
    cond_df: pd.DataFrame,
    estimation_start: str,
    estimation_end: str,
) -> pd.DataFrame:
    """Prepare lagged, demeaned conditioning variables.

    Steps:
    1. Lag each variable by one month: cond_df.shift(1)
    2. Restrict to estimation sample [estimation_start, estimation_end]
    3. Demean each lagged series over the estimation sample: subtract mean

    Returns DataFrame of lagged-demeaned conditioning variables.
    """
    lagged = cond_df.shift(1)
    sample = lagged.loc[estimation_start:estimation_end]
    demeaned = sample - sample.mean()
    return demeaned


def create_interaction_terms(
    cond_df_demeaned: pd.DataFrame,
    mkt_rf: pd.Series,
) -> pd.DataFrame:
    """Create interaction terms: z_(t-1,dm) * Mkt-RF_t.

    For each conditioning variable z, compute z_lagged_demeaned * Mkt-RF.
    Returns DataFrame with interaction columns named 'z_{var}_x_MktRF'.
    """
    aligned_mkt = mkt_rf.reindex(cond_df_demeaned.index)
    interactions = {
        f"z_{col}_x_MktRF": cond_df_demeaned[col] * aligned_mkt
        for col in cond_df_demeaned.columns
    }
    return pd.DataFrame(interactions, index=cond_df_demeaned.index)


def run_conditional_six_factor_regression(
    excess_returns: pd.Series,
    factors: pd.DataFrame,
    interaction_terms: pd.DataFrame,
    asset_name: str = "Asset",
) -> dict:
    """Estimate conditional Ferson-Schadt six-factor OLS regression.

    Model:
        Ri - Rf = alpha + beta*Mkt-RF + delta'*[z_dm * Mkt-RF]
                  + b2*SMB + b3*HML + b4*RMW + b5*CMA + b6*MOM + e

    Returns dict with alpha, betas, interaction_coefs, t_stats, p_values,
    adj_r2, n_obs.
    Paper targets: AI alpha ~1.25, BC alpha ~3.38.
    """
    common_idx = (
        excess_returns.index
        .intersection(factors.index)
        .intersection(interaction_terms.index if not interaction_terms.empty else excess_returns.index)
    )
    y = excess_returns.loc[common_idx]

    parts = [factors.loc[common_idx]]
    if not interaction_terms.empty:
        parts.append(interaction_terms.loc[common_idx])
    X = pd.concat(parts, axis=1)
    X = sm.add_constant(X)
    mask = X.notna().all(axis=1) & y.notna()
    X = X.loc[mask]
    y = y.loc[mask]

    model = sm.OLS(y, X).fit()

    factor_names = list(factors.columns)
    interaction_names = list(interaction_terms.columns) if not interaction_terms.empty else []

    betas = {name: model.params[name] for name in factor_names if name in model.params}
    interaction_coefs = {name: model.params[name] for name in interaction_names if name in model.params}

    return {
        "asset": asset_name,
        "alpha": float(model.params["const"]),
        "betas": betas,
        "interaction_coefs": interaction_coefs,
        "t_stats": model.tvalues.to_dict(),
        "p_values": model.pvalues.to_dict(),
        "adj_r2": float(model.rsquared_adj),
        "n_obs": int(model.nobs),
        "alpha_t_stat": float(model.tvalues["const"]),
        "alpha_p_value": float(model.pvalues["const"]),
    }


def build_conditional_results_table(
    ai_result: dict,
    bc_result: dict,
) -> pd.DataFrame:
    """Build Table 7-style conditional alpha summary.

    Note: paper lists conditional alphas without t-stats per description.
    Full diagnostics are captured in the returned DataFrame rows.
    """
    rows = []
    for result in (ai_result, bc_result):
        row: dict = {
            "Asset": result["asset"],
            "Alpha": result["alpha"],
            "Alpha_t_stat": result["alpha_t_stat"],
            "Alpha_p_value": result["alpha_p_value"],
            "Adj_R2": result["adj_r2"],
            "N_obs": result["n_obs"],
        }
        for name, val in result["betas"].items():
            row[f"beta_{name}"] = val
        for name, val in result["interaction_coefs"].items():
            row[name] = val
        rows.append(row)
    return pd.DataFrame(rows).set_index("Asset")
