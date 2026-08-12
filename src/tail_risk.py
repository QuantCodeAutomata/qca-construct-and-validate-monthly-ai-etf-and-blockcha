import numpy as np
import pandas as pd
from scipy import stats

# Custom historical VaR/CVaR — Context7 found no library equivalent for exact paper method


def compute_historical_var(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Historical (empirical) VaR at given confidence level.

    VaR_95 = 5th percentile of return distribution (negative = loss).
    Uses np.percentile with method='linear'.
    Returns negative value (loss) in percentage points.

    Paper targets:
        AI: -7.34,  BC: -11.64
        SP1500_IT: -8.15, NASDAQ_TECH: -7.54, Russell3000: -8.68
    """
    clean = returns.dropna().to_numpy()
    return float(np.percentile(clean, (1.0 - confidence_level) * 100.0, method="linear"))


def compute_historical_cvar(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Historical CVaR = mean of returns <= VaR threshold.

    CVaR >= VaR in absolute value (more negative).
    Paper targets:
        AI: -9.31,  BC: -15.64
        SP1500_IT: -9.25, NASDAQ_TECH: -9.12, Russell3000: -11.21
    """
    clean = returns.dropna()
    var_threshold = compute_historical_var(clean, confidence_level)
    tail = clean[clean <= var_threshold]
    return float(tail.mean())


def compute_parametric_var(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Parametric (Normal) VaR = mu + sigma * z_alpha.

    z_alpha = stats.norm.ppf(1 - confidence_level) for left tail.
    Secondary / robustness check.
    """
    clean = returns.dropna()
    mu = float(clean.mean())
    sigma = float(clean.std(ddof=1))
    z_alpha = stats.norm.ppf(1.0 - confidence_level)
    return mu + sigma * z_alpha


def compute_parametric_cvar(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Parametric CVaR under normality.

    CVaR = mu - sigma * phi(z_alpha) / (1 - confidence_level)
    where phi is the standard normal PDF.
    Secondary / robustness check.
    """
    clean = returns.dropna()
    mu = float(clean.mean())
    sigma = float(clean.std(ddof=1))
    z_alpha = stats.norm.ppf(1.0 - confidence_level)
    cvar = mu - sigma * stats.norm.pdf(z_alpha) / (1.0 - confidence_level)
    return float(cvar)


def compute_tail_risk_table(
    returns_df: pd.DataFrame,
    confidence_level: float = 0.95,
    method: str = "historical",
) -> pd.DataFrame:
    """Compute VaR and CVaR for all columns.

    Returns DataFrame with rows=['VaR', 'CVaR'], columns=asset names.
    method: 'historical' (default) or 'parametric'.
    """
    if method == "historical":
        var_fn = lambda s: compute_historical_var(s, confidence_level)  # noqa: E731
        cvar_fn = lambda s: compute_historical_cvar(s, confidence_level)  # noqa: E731
    else:
        var_fn = lambda s: compute_parametric_var(s, confidence_level)  # noqa: E731
        cvar_fn = lambda s: compute_parametric_cvar(s, confidence_level)  # noqa: E731

    var_row = {col: var_fn(returns_df[col]) for col in returns_df.columns}
    cvar_row = {col: cvar_fn(returns_df[col]) for col in returns_df.columns}
    return pd.DataFrame([var_row, cvar_row], index=["VaR", "CVaR"])


def validate_var_cvar_relationship(var: float, cvar: float) -> bool:
    """CVaR should be <= VaR (more negative) for loss measures.

    Both expressed as negative values (losses).
    Returns True when the relationship holds.
    """
    return cvar <= var
