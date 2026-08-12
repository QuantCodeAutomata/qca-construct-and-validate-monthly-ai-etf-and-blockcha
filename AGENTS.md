# Project: AI ETFs & Blockchain ETFs – Quantitative Finance Study

## Project Layout
```
/workspace/project/
  src/                  # Shared library modules (no __init__.py to create)
  exp/                  # Runnable experiment scripts (run_expN.py)
  tests/                # Pytest tests (test_expN.py)
  results/              # Auto-created output: CSVs, JSONs, PNGs
  data/                 # Optional: master_data.csv with real Morningstar data
```

## Implemented Files (Experiments 1–4)
| File | Purpose |
|------|---------|
| `src/descriptive_stats.py` | Table-1/Table-2 stats and correlation utilities |
| `src/performance_metrics.py` | Sharpe, Sortino, Omega; portfolio construction |
| `src/portfolio_opt.py` | EfficientFrontier (PyPortfolioOpt) + custom Risk Parity |
| `src/factor_models.py` | FF5+MOM six-factor OLS regression; significance stars |
| `exp/run_exp1.py` | Descriptive statistics + correlation heatmap |
| `exp/run_exp2.py` | Risk-adjusted performance metrics + portfolio analysis |
| `exp/run_exp3.py` | Static portfolio optimisation (6 portfolios) |
| `exp/run_exp4.py` | Unconditional six-factor alpha regressions |
| `tests/test_exp1.py` | 7 pytest tests for descriptive_stats module |
| `tests/test_exp2.py` | 7 pytest tests for performance_metrics module |
| `tests/test_exp3.py` | 7 pytest tests for portfolio_opt module |
| `tests/test_exp4.py` | 6 pytest tests for factor_models module |

## Key Design Decisions

### Returns Convention
- All returns are in **percentage points** (e.g. 4.23, not 0.0423).

### Metric Formulas
- **Sharpe** = `mean(R − Rf) / std(R, ddof=1)` — denominator is `std(R)`, not `std(excess)`.
- **Sortino** = `mean(R − target) / sqrt(mean(min(R−target, 0)²))`, target=0%.
- **Omega** = `sum(max(R−τ, 0)) / sum(max(τ−R, 0))`, τ=0%.

### Edge-Case Handling (performance_metrics.py)
| Condition | Sharpe | Sortino | Omega |
|-----------|--------|---------|-------|
| std(R)=0 | `nan` | — | — |
| downside_dev=0, mean>0 | — | `+inf` | — |
| downside_dev=0, mean=0 | — | `nan` | — |
| losses=0, gains>0 | — | — | `+inf` |
| losses=0, gains=0 | — | — | `nan` |

### NaN / Inception Handling
- `compute_descriptive_stats` uses `skipna=True` — never backfills pre-inception NaN.
- `compute_universe_summary` counts non-NaN ETF columns per month.
- Equal-weight theme returns use `df.mean(axis=1, skipna=True)` — months with fewer ETFs are still computed with however many are available.

### Arithmetic Consistency Check (run_exp2.py)
`verify_arithmetic_consistency` compares each portfolio's mean against its
weighted-component means **over the same valid-month window** (not the full
sample). This ensures the identity holds exactly even when AI/BC have
pre-inception NaN rows.

### Data Priority (both exp scripts)
1. Synthetic baseline (seed=42, always generated).
2. `data/master_data.csv` overrides matching columns if file exists.
3. yfinance real data overrides matching columns if download succeeds.

### yfinance Download Pattern
```python
raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
close = raw["Close"]
if isinstance(close, pd.DataFrame):
    close = close.squeeze()
monthly = close.resample("ME").last().pct_change() * 100
```

### Synthetic Data Parameters (seed=42)
| Column | mean (% pts) | std (% pts) |
|--------|-------------|------------|
| AI | 4.23 | 27.39 |
| BC | 5.39 | 36.55 |
| SP1500IT | 2.5 | 5.5 |
| NASDAQ100 | 2.0 | 5.0 |
| RUSSELL3000 | 1.0 | 4.5 |

### Portfolio Definitions
```
Port_A = 0.5 * AI + 0.5 * RUSSELL3000
Port_B = 0.5 * BC + 0.5 * RUSSELL3000
Port_C = 0.5 * AI + 0.5 * BC
Port_D = (AI + BC + RUSSELL3000) / 3
```

### Experiment 3 – Portfolio Optimisation (portfolio_opt.py)
- PyPortfolioOpt `EfficientFrontier` v1.6.0: `portfolio_performance` does NOT annualise — output is in the same time-unit as the input.
- Always call `_normalize_weights(dict(ef.clean_weights()))` after `clean_weights()` to compensate for PyPortfolioOpt's 5-decimal rounding (can drift ±1e-5 from 1.0).
- Risk Parity uses **SLSQP multi-start** (equal-weight + inverse-vol + per-asset-biased starts) because the pairwise objective `sum_ij (RC_i − RC_j)²` has a local minimum at boundary corners (e.g., w_i ≈ 0 for the low-vol asset). Bounds set to `(1e-4, 1.0)` to avoid degenerate corners.
- Inverse-volatility weights `w_i ∝ 1/σ_i` are the exact ERC solution for uncorrelated assets and serve as the primary starting point.
- Unit flow: raw returns in % → divide by 100 for EfficientFrontier → multiply by 100 for output; rf_mean in % → divide by 100 for `risk_free_rate` parameter.

### Experiment 4 – Factor Models (factor_models.py)
- `pandas_datareader` FF5: columns `['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']`; Momentum dataset: column `'Mom'` (strip whitespace to handle variations).
- Factor index is `pandas.Period` type; convert via `index.to_timestamp(how='end')` to get month-end `DatetimeIndex`.
- Factor values from datareader are already in **percentage points** (e.g., 1.5 = 1.5%). No scaling needed when regressing against returns in %.
- Significance convention (nonstandard per paper): `***` for p < 0.01, `**` for p < 0.10, nothing otherwise.
- Index alignment between yfinance data (month-end) and FF factors (Period-converted to month-end) can have off-by-one day. Fallback: align on year-month period if exact match < 12 obs.
- Paper targets (AI alpha ≈ 1.13%, BC alpha ≈ 3.18%) differ from yfinance-proxy results due to different ETF universe and time window.

## Running Tests
```bash
cd /workspace/project
python -m pytest tests/ -v
```

## Running Experiments
```bash
python exp/run_exp1.py   # produces results/exp1_*.{csv,json,png}
python exp/run_exp2.py   # produces results/exp2_*.{csv,json,png}
python exp/run_exp3.py   # produces results/exp3_*.{csv,json,png}
python exp/run_exp4.py   # produces results/exp4_*.{csv,json,png}
```

## Dependencies
All available in the environment: `pandas`, `numpy`, `matplotlib`, `seaborn`,
`scipy`, `statsmodels`, `pyportfolioopt` (v1.6.0), `skfolio`, `yfinance`,
`pandas_datareader`, `pytest`.
Python 3.12.13.

## Paper Targets (Table 1)
| Theme | mean (% /mo) | std | ratio |
|-------|-------------|-----|-------|
| AI ETF | 4.23 | 27.39 | 0.15 |
| Blockchain ETF | 5.39 | 36.55 | 0.15 |

Real yfinance data will deviate from these (Morningstar universe differs).

---

## Implemented Files (Experiments 5–7)
| File | Purpose |
|------|---------|
| `src/conditional_models.py` | Ferson-Schadt conditional six-factor alpha (lagging, demeaning, interactions) |
| `src/timing_models.py` | Treynor-Mazuy unconditional + conditional market-timing models |
| `src/tail_risk.py` | Historical and parametric VaR / CVaR at 95% confidence |
| `exp/run_exp5.py` | Conditional six-factor alpha regressions; saves 4 output files |
| `exp/run_exp6.py` | TM timing regressions (unconditional + conditional); saves 4 output files |
| `exp/run_exp7.py` | VaR/CVaR for AI, BC, and 3 benchmarks; saves 5 output files |
| `tests/test_exp5.py` | 6 pytest tests for conditional_models |
| `tests/test_exp6.py` | 6 pytest tests for timing_models |
| `tests/test_exp7.py` | 7 pytest tests for tail_risk |

## Exp 5–7 Design Decisions

### yfinance MultiIndex Fix (critical)
Newer yfinance versions return a MultiIndex column header. Always flatten before use:
```python
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
if isinstance(close, pd.DataFrame):
    close = close.iloc[:, 0]
```

### Never use `or` on pandas Series
`series_a or series_b` raises `ValueError`. Use explicit `is None` check:
```python
ai_ret = _load_yf_monthly_pct("BOTZ", start, end)
if ai_ret is None:
    ai_ret = _load_yf_monthly_pct("ARKQ", start, end)
```

### Conditioning Variables (Exp 5 & 6)
- Lag each variable by 1 month (`cond_df.shift(1)`) then restrict and demean.
- Interaction terms: `z_lagged_demeaned * Mkt-RF`, named `z_{var}_x_MktRF`.
- FRED series: `TB3MS`, `GS10`, `BAA`, `AAA`; derive `SLOPE = GS10 - TR3M`, `QS = BAA - AAA`.
- If FRED download fails → synthetic random walk series (seed=42+2).

### Treynor-Mazuy (Exp 6)
- No Fama-French factors in this model (per paper specification).
- Unconditional: 3 params (const, Mkt-RF, Mkt-RF²).
- Conditional: adds z_dm*Mkt-RF interaction columns between Mkt-RF and Mkt-RF².

### VaR/CVaR (Exp 7)
- `compute_historical_var`: `np.percentile(returns, 5, method='linear')` → negative.
- `compute_historical_cvar`: `mean(returns[returns <= VaR])` → more negative than VaR.
- `validate_var_cvar_relationship(var, cvar)`: returns `True` iff `cvar <= var`.
- Proxy tickers: AI→BOTZ/ARKQ, BC→BLOK, SP1500_IT→IYW, NASDAQ_TECH→QQQ, RUSSELL3000→IWV.

### Paper Targets (Exp 5–7)
**Conditional alphas (monthly %):** AI ~1.25, BC ~3.38
**Treynor-Mazuy:**
- Unconditional: AI α~0.74 β₂~0.03 | BC α~1.38 β₂~0.04
- Conditional:   AI α~2.87 β₂~-0.08 | BC α~0.87 β₂~0.08

**VaR/CVaR (95%, historical, monthly %):**
| Asset | VaR | CVaR |
|-------|-----|------|
| AI | -7.34 | -9.31 |
| BC | -11.64 | -15.64 |
| SP1500_IT | -8.15 | -9.25 |
| NASDAQ_TECH | -7.54 | -9.12 |
| Russell3000 | -8.68 | -11.21 |

With yfinance real data, magnitude deviations are expected; BC should remain most risky.

## Full Test Command (Exp 1–7)
```bash
cd /workspace/project
python -m pytest tests/ -v
```
