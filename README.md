# AI ETF & Blockchain ETF — Quantitative Finance Study

A systematic empirical analysis of thematic exchange-traded funds focused on
**Artificial Intelligence / Robotics** and **Blockchain / Crypto-Equity**
strategies, evaluated against broad-market benchmarks and standard
asset-pricing factors over the period **January 2010 – March 2025**.

---

## Project Structure

```
project/
├── src/
│   ├── __init__.py
│   ├── config.py          # All constants: tickers, dates, URLs, FRED series
│   ├── data_loader.py     # Data download and aggregation functions
│   └── utils.py           # Shared utility functions
├── exp/
│   ├── __init__.py
│   └── ...                # One module per experiment (exp1.py … exp7.py)
├── tests/
│   ├── __init__.py
│   └── ...                # Pytest test suite
├── data/
│   ├── README.md          # Data-source documentation and ambiguity log
│   ├── master_data.csv    # Auto-generated aligned panel (git-ignored)
│   └── replication_log.txt# Audit log of API calls and decisions (git-ignored)
├── results/
│   └── RESULTS.md         # Summary of empirical findings
├── .gitignore
├── README.md              # This file
└── requirements.txt
```

---

## ETF Universes

| Theme | Tickers |
|---|---|
| AI / Robotics | BOTZ, ROBO, AIQ, IRBO, THNQ, AIEQ, ARKQ, QTUM |
| Blockchain / Crypto-Equity | BLOK, BITQ, BKCH, LEGR, BCDF |

**Benchmarks (proxy ETFs):**  XLK (S&P 1500 IT), QQQ (Nasdaq-100 Tech),
IWV (Russell 3000 broad market).

---

## Seven Experiments

### Experiment 1 — Descriptive Performance Statistics
Compute and compare full-sample summary statistics (annualised return,
volatility, Sharpe ratio, maximum drawdown, skewness, kurtosis) for the
AI and Blockchain theme portfolios against all three benchmarks.  Tables are
disaggregated by sub-period (pre-/post-2017 AI ETF critical mass; pre-/post-2018
Blockchain ETF launch).

### Experiment 2 — CAPM & Fama-French 5-Factor Alpha
Estimate single-factor CAPM and the five-factor Fenchel-French (2015) model
for both theme portfolios.  Report intercepts (alpha), factor loadings (betas),
adjusted R², and heteroskedasticity-robust standard errors (Newey-West with
optimal lag selection).  Assess whether thematic ETFs generate statistically
significant risk-adjusted excess returns relative to each benchmark.

### Experiment 3 — Carhart (1997) 4-Factor + 6-Factor Models
Extend Experiment 2 with the Momentum factor (MOM) and the full six-factor
model (Mkt-RF, SMB, HML, RMW, CMA, MOM).  Compare information ratios and
alpha stability across factor specifications.

### Experiment 4 — Conditional Performance with Macro Variables
Run conditional CAPM and conditional FF5 regressions in which alpha and
market beta are allowed to vary as linear functions of lagged conditioning
variables (term spread SLOPE, credit spread QS, dividend yield DIVYLD, and
short rate TR3M) following Ferson & Schadt (1996).  Test whether apparent
unconditional alpha survives conditioning on public information.

### Experiment 5 — Rolling-Window Factor Regressions
Estimate 36-month rolling-window FF5 + MOM regressions to track time-varying
alpha and market-beta for both theme portfolios.  Identify structural breaks
in performance linked to market events (COVID-19 crash, 2022 rate-hike cycle,
2023 AI boom).

### Experiment 6 — Portfolio Optimisation and Mean-Variance Frontier
Construct mean-variance efficient frontiers incorporating the AI and
Blockchain themes alongside the benchmark proxies.  Use the Black-Litterman
model (via `pypfopt`) and robust covariance estimation (Ledoit-Wolf shrinkage)
to generate optimal portfolio weights.  Evaluate out-of-sample Sharpe ratios
with expanding-window walk-forward testing.

### Experiment 7 — Tail Risk and Drawdown Analysis
Measure tail risk (CVaR/Expected Shortfall at 95 % and 99 % confidence) and
characterise drawdown profiles (duration, depth, recovery time) for both
themes vs. benchmarks.  Use the `arch` package to fit GARCH(1,1) volatility
models and compare conditional volatility dynamics across themes.  Bootstrap
confidence intervals are reported for all tail risk estimates.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set the Massive API key
export MASSIVE_TOKEN="your_key_here"

# 3. Download all data (saves data/master_data.csv)
python - <<'EOF'
from src.data_loader import load_all_data
data = load_all_data()
print("Loaded keys:", list(data.keys()))
EOF

# 4. Run the test suite
pytest tests/
```

---

## Data Sources

| Source | What | How |
|---|---|---|
| Massive API | Daily ETF & benchmark closing prices | `massive.RESTClient` |
| yfinance | Benchmark fallback | `yf.download(..., interval='1mo')` |
| Ken French Data Library | FF5 factors + Momentum | `pandas_datareader.famafrench` |
| FRED | Macro conditioning variables | `pandas_datareader.data.DataReader(..., 'fred')` |

See `data/README.md` for full documentation, universe definition rationale,
and the ambiguity log.

---

## Dependencies

See `requirements.txt`.  Key packages: `pandas`, `numpy`, `statsmodels`,
`arch`, `pypfopt`, `skfolio`, `quantstats`, `massive`, `pandas-datareader`,
`yfinance`.

---

## Citation / Replication

All intermediate data artefacts, API call logs, and implementation decisions
are recorded in `data/replication_log.txt` (auto-generated, git-ignored).
The aligned master panel is saved to `data/master_data.csv` on each call to
`load_all_data()`.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
