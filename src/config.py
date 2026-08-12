import pandas as pd

# ---------------------------------------------------------------------------
# Sample period
# ---------------------------------------------------------------------------
START_DATE = '2010-01-01'
END_DATE   = '2025-03-31'

MONTH_END_DATES = pd.date_range(start=START_DATE, end=END_DATE, freq='ME')

# ---------------------------------------------------------------------------
# ETF universes
# ---------------------------------------------------------------------------
# U.S.-listed, non-leveraged, inception-aware AI ETFs
AI_ETF_TICKERS = ['BOTZ', 'ROBO', 'AIQ', 'IRBO', 'THNQ', 'AIEQ', 'ARKQ', 'QTUM']

# U.S.-listed, non-leveraged Blockchain / crypto-equity ETFs
BLOCKCHAIN_ETF_TICKERS = ['BLOK', 'BITQ', 'BKCH', 'LEGR', 'BCDF']

# ---------------------------------------------------------------------------
# Benchmark proxies (exact indices unavailable via free API)
#   SP1500_IT       -> XLK  (SPDR Technology Select Sector; S&P 1500 IT proxy)
#   NASDAQ100_TECH  -> QQQ  (Invesco QQQ Trust; Nasdaq-100 tech proxy)
#   RUSSELL3000     -> IWV  (iShares Russell 3000 ETF; broad market proxy)
# ---------------------------------------------------------------------------
BENCHMARK_TICKERS = {
    'SP1500_IT':      'XLK',
    'NASDAQ100_TECH': 'QQQ',
    'RUSSELL3000':    'IWV',
}

# ---------------------------------------------------------------------------
# Fama-French factor data (Ken French Data Library)
# ---------------------------------------------------------------------------
FF5_URL = (
    'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
    'F-F_Research_Data_5_Factors_2x3_CSV.zip'
)
MOM_URL = (
    'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
    'F-F_Momentum_Factor_CSV.zip'
)

# ---------------------------------------------------------------------------
# Return aggregation
# ---------------------------------------------------------------------------
AGGREGATION_METHOD = 'equal_weight'   # Options: 'equal_weight', 'asset_weight'

# ---------------------------------------------------------------------------
# Risk-free rate
# ---------------------------------------------------------------------------
RF_TICKER = '^IRX'   # 13-week T-bill annualised yield from Yahoo Finance

# ---------------------------------------------------------------------------
# FRED macro conditioning variables
# ---------------------------------------------------------------------------
FRED_SERIES = {
    'TR3M':     'TB3MS',            # 3-month Treasury bill rate
    'GS10':     'GS10',             # 10-year Treasury constant maturity yield
    'BAA':      'BAA',              # Moody's Baa corporate bond yield
    'AAA':      'AAA',              # Moody's Aaa corporate bond yield
    'SP500_DIV': 'SP500DividendYield',  # S&P 500 dividend yield
}
