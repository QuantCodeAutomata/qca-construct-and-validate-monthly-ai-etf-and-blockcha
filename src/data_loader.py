import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
import pandas_datareader.data as web
import requests
import yfinance as yf

from src.config import (
    AI_ETF_TICKERS,
    AGGREGATION_METHOD,
    BENCHMARK_TICKERS,
    BLOCKCHAIN_ETF_TICKERS,
    END_DATE,
    FF5_URL,
    FRED_SERIES,
    MONTH_END_DATES,
    MOM_URL,
    START_DATE,
)
from src.utils import log_implementation_decision

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
LOG_PATH = os.path.join(DATA_DIR, 'replication_log.txt')


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _fetch_massive_ticker(ticker: str, start: str, end: str) -> pd.Series:
    """Fetch daily close prices for one ticker from the Massive API.

    Returns a pd.Series indexed by date with the name set to *ticker*.
    Raises on any API failure so callers can handle the exception.
    """
    from massive import RESTClient  # local import so missing package only fails here
    client = RESTClient(api_key=os.getenv('MASSIVE_TOKEN'))
    records = []
    for agg in client.list_aggs(
        ticker=ticker,
        multiplier=1,
        timespan='day',
        from_=start,
        to=end,
        limit=50000,
    ):
        records.append({
            'date': pd.Timestamp(agg.timestamp, unit='ms'),
            'close': agg.close,
        })
    if not records:
        raise ValueError(f"Massive returned zero bars for {ticker}")
    s = pd.DataFrame(records).set_index('date')['close']
    s.name = ticker
    return s


def _parse_ff_zip(url: str, col_names: list) -> pd.DataFrame:
    """Download a Ken French ZIP and extract the monthly data section.

    Rows whose first whitespace-delimited token is a 6-digit YYYYMM integer
    are treated as monthly observations; all other rows are skipped.

    Parameters
    ----------
    url : str
        Direct download URL for the Ken French ZIP archive.
    col_names : list of str
        Expected column names for the data columns (excludes the date column).

    Returns
    -------
    pd.DataFrame
        Monthly data with month-end DatetimeIndex, columns = *col_names*.
    """
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        raw_text = z.read(csv_name).decode('utf-8', errors='replace')

    rows = []
    for line in raw_text.splitlines():
        tokens = re.split(r'\s+', line.strip())
        if tokens and re.match(r'^\d{6}$', tokens[0]):
            rows.append(tokens)

    if not rows:
        return pd.DataFrame()

    n_data_cols = len(rows[0]) - 1
    header = col_names[:n_data_cols]
    df = pd.DataFrame(rows, columns=['Date'] + header)
    df = df.set_index('Date')
    df.index = pd.to_datetime(df.index, format='%Y%m') + pd.offsets.MonthEnd(0)
    df = df.apply(pd.to_numeric, errors='coerce')
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_etf_returns_massive(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download monthly ETF returns from the Massive API.

    Daily bars are fetched for each ticker, resampled to month-end close
    prices, and then converted to percentage-point monthly returns.
    Pre-inception periods produce NaN values; no backfilling is applied.

    Parameters
    ----------
    tickers : list of str
        ETF ticker symbols.
    start, end : str
        Sample window in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        Columns = tickers, index = month-end dates, values = % monthly returns.
    """
    _ensure_data_dir()
    price_dict: dict[str, pd.Series] = {}

    for t in tickers:
        try:
            s = _fetch_massive_ticker(t, start, end)
            price_dict[t] = s
            log_implementation_decision(
                LOG_PATH,
                f"Massive download OK: {t}",
                f"Retrieved {len(s)} daily bars.",
            )
        except Exception as exc:
            log_implementation_decision(
                LOG_PATH,
                f"Massive download FAILED: {t}",
                f"Error: {exc}  →  column will be all-NaN (pre-inception / missing).",
            )
            price_dict[t] = pd.Series(dtype=float, name=t)

    if not any(not s.empty for s in price_dict.values()):
        # No ticker had any data; return an empty frame with proper index
        return pd.DataFrame(np.nan, index=MONTH_END_DATES, columns=tickers)

    price_df = pd.DataFrame(price_dict)
    monthly_prices = price_df.resample('ME').last()
    monthly_returns = monthly_prices.pct_change() * 100
    return monthly_returns


def compute_theme_returns(etf_returns: pd.DataFrame,
                          method: str = 'equal_weight') -> pd.Series:
    """Aggregate individual ETF returns into a theme-level monthly series.

    The cross-sectional mean is computed using only the ETFs that have valid
    (non-NaN) observations in each month, naturally respecting inception dates.
    No backfilling or forward-filling is performed.

    Parameters
    ----------
    etf_returns : pd.DataFrame
        Monthly ETF returns with month-end DatetimeIndex.
    method : str
        Aggregation scheme.  Only 'equal_weight' is currently implemented.

    Returns
    -------
    pd.Series
        Monthly theme returns (% points).  NaN where every constituent ETF
        lacks data (e.g., before any fund in the theme launched).
    """
    if method == 'equal_weight':
        # skipna=True → NaN only when ALL ETFs are NaN for a given month
        theme = etf_returns.mean(axis=1, skipna=True)
        # Force all-NaN rows to remain NaN (mean of zero valid values → NaN)
        all_nan_mask = etf_returns.isna().all(axis=1)
        theme[all_nan_mask] = np.nan
        return theme

    raise NotImplementedError(
        f"Aggregation method '{method}' is not implemented.  "
        "Supported: 'equal_weight'."
    )


def download_benchmark_returns_massive(benchmark_tickers: dict,
                                       start: str, end: str) -> pd.DataFrame:
    """Download benchmark proxy monthly returns from the Massive API.

    Falls back to yfinance when Massive is unavailable or returns no data.

    Parameters
    ----------
    benchmark_tickers : dict
        Mapping of benchmark label -> proxy ETF ticker,
        e.g. ``{'SP1500_IT': 'XLK', ...}``.
    start, end : str
        Sample window in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        Monthly returns (% points), columns = benchmark labels,
        index = month-end dates.
    """
    _ensure_data_dir()
    result: dict[str, pd.Series] = {}

    for name, ticker in benchmark_tickers.items():
        # ---- Massive (primary) ----
        try:
            s = _fetch_massive_ticker(ticker, start, end)
            monthly = s.resample('ME').last().pct_change() * 100
            monthly.name = name
            result[name] = monthly
            log_implementation_decision(
                LOG_PATH,
                f"Benchmark via Massive OK: {name} ({ticker})",
                f"Retrieved {len(s)} daily bars.",
            )
            continue
        except Exception as exc_massive:
            log_implementation_decision(
                LOG_PATH,
                f"Benchmark Massive FAILED: {name} ({ticker})",
                f"Error: {exc_massive}  →  falling back to yfinance.",
            )

        # ---- yfinance (fallback) ----
        try:
            raw = yf.download(
                ticker, start=start, end=end,
                interval='1mo', progress=False, auto_adjust=True,
            )
            if raw.empty:
                raise ValueError("yfinance returned an empty DataFrame")

            # Handle both old (multi-level) and new yfinance column structures
            if isinstance(raw.columns, pd.MultiIndex):
                prices = raw['Close'][ticker].squeeze()
            elif 'Close' in raw.columns:
                prices = raw['Close'].squeeze()
            else:
                prices = raw.iloc[:, 0].squeeze()

            prices.index = prices.index + pd.offsets.MonthEnd(0)
            monthly = prices.pct_change() * 100
            monthly.name = name
            result[name] = monthly
            log_implementation_decision(
                LOG_PATH,
                f"Benchmark via yfinance OK: {name} ({ticker})",
                f"Retrieved {len(monthly)} monthly bars.",
            )
        except Exception as exc_yf:
            log_implementation_decision(
                LOG_PATH,
                f"Benchmark FAILED entirely: {name} ({ticker})",
                f"yfinance error: {exc_yf}  →  column will be all-NaN.",
            )
            result[name] = pd.Series(dtype=float, name=name)

    return pd.DataFrame(result)


def download_ff_factors(start: str, end: str) -> pd.DataFrame:
    """Download Fama-French 5 factors + Momentum from the Ken French data library.

    Attempts ``pandas_datareader.famafrench`` first; falls back to direct ZIP
    download using ``FF5_URL`` and ``MOM_URL`` from ``src.config``.

    Parameters
    ----------
    start, end : str
        Sample window in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        Monthly factors in percentage points, month-end DatetimeIndex,
        columns = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM', 'RF'].
    """
    _ensure_data_dir()
    start_ts = pd.Timestamp(start)
    end_ts   = pd.Timestamp(end)

    factors: pd.DataFrame | None = None

    # ---- pandas_datareader (primary) ----
    try:
        ff5_raw = web.DataReader(
            'F-F_Research_Data_5_Factors_2x3', 'famafrench',
            start=start, end=end,
        )[0]
        mom_raw = web.DataReader(
            'F-F_Momentum_Factor', 'famafrench',
            start=start, end=end,
        )[0]

        # PeriodIndex → month-end DatetimeIndex
        ff5_raw.index = ff5_raw.index.to_timestamp(how='end').normalize()
        mom_raw.index = mom_raw.index.to_timestamp(how='end').normalize()

        factors = ff5_raw.join(mom_raw[['Mom']], how='outer')
        factors = factors.rename(columns={'Mom': 'MOM'})
        log_implementation_decision(
            LOG_PATH,
            "FF factors via pandas_datareader",
            f"Downloaded {len(factors)} monthly observations.",
        )
    except Exception as exc_pdr:
        log_implementation_decision(
            LOG_PATH,
            "FF factors fallback to direct URL download",
            f"pandas_datareader error: {exc_pdr}  →  using Ken French ZIP URLs.",
        )

    # ---- direct ZIP download (fallback) ----
    if factors is None:
        ff5_cols = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']
        mom_cols = ['MOM']
        ff5  = _parse_ff_zip(FF5_URL,  ff5_cols)
        mom  = _parse_ff_zip(MOM_URL,  mom_cols)
        factors = ff5.join(mom, how='outer')
        log_implementation_decision(
            LOG_PATH,
            "FF factors via direct ZIP download",
            f"Parsed {len(factors)} monthly rows from Ken French ZIPs.",
        )

    factors = factors.loc[
        (factors.index >= start_ts) & (factors.index <= end_ts)
    ].copy()

    # Guarantee all expected columns exist
    expected = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM', 'RF']
    for col in expected:
        if col not in factors.columns:
            factors[col] = np.nan

    return factors[expected]


def download_fred_series(series_ids: dict, start: str, end: str) -> pd.DataFrame:
    """Download FRED macro series used as conditioning variables.

    Retrieves raw series and computes derived spreads:
    * ``SLOPE``  = GS10 − TR3M  (term spread, %)
    * ``QS``     = BAA − AAA    (quality / credit spread, %)
    * ``DIVYLD`` = SP500_DIV    (S&P 500 dividend yield, %)

    Parameters
    ----------
    series_ids : dict
        Mapping of friendly name -> FRED series ID (from ``src.config.FRED_SERIES``).
    start, end : str
        Sample window in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        Monthly conditioning variables aligned to month-end dates.
    """
    fred_id_list = list(series_ids.values())
    raw = web.DataReader(fred_id_list, 'fred', start=start, end=end)
    raw.columns = list(series_ids.keys())

    # Align to month-end and forward-fill within each month (last obs of month)
    raw.index = raw.index + pd.offsets.MonthEnd(0)
    df = raw.resample('ME').last()

    # Derived series
    if {'GS10', 'TR3M'}.issubset(df.columns):
        df['SLOPE'] = df['GS10'] - df['TR3M']
    if {'BAA', 'AAA'}.issubset(df.columns):
        df['QS'] = df['BAA'] - df['AAA']
    if 'SP500_DIV' in df.columns:
        df['DIVYLD'] = df['SP500_DIV']

    start_ts = pd.Timestamp(start)
    end_ts   = pd.Timestamp(end)
    return df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()


def load_all_data(aggregation_method: str = AGGREGATION_METHOD) -> dict:
    """Master loader: download, align, and return all project data.

    Saves ``data/master_data.csv`` and appends entries to
    ``data/replication_log.txt`` for reproducibility.

    Parameters
    ----------
    aggregation_method : str
        Passed through to ``compute_theme_returns``.

    Returns
    -------
    dict
        Keys (all values are month-end aligned):

        Theme returns (pd.Series, % pts):
          'AI', 'BC'

        Benchmark returns (pd.Series, % pts):
          'SP1500_IT', 'NASDAQ100_TECH', 'RUSSELL3000'

        Fama-French factors (pd.Series, % pts):
          'RF', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM'

        Conditioning variables (pd.Series, level in %):
          'TR3M', 'SLOPE', 'QS', 'DIVYLD'

        DataFrames for downstream analysis:
          'ai_etf_returns_df'   – raw per-ETF AI returns
          'bc_etf_returns_df'   – raw per-ETF Blockchain returns
          'returns_df'          – AI, BC, and benchmark columns combined
          'factors_df'          – Fama-French factor DataFrame
          'cond_df'             – conditioning variables DataFrame
    """
    _ensure_data_dir()

    log_implementation_decision(
        LOG_PATH,
        "load_all_data — START",
        f"aggregation_method={aggregation_method!r}, "
        f"START_DATE={START_DATE}, END_DATE={END_DATE}",
    )

    # 1. Individual ETF returns
    ai_etf_ret = download_etf_returns_massive(AI_ETF_TICKERS, START_DATE, END_DATE)
    bc_etf_ret = download_etf_returns_massive(BLOCKCHAIN_ETF_TICKERS, START_DATE, END_DATE)

    # 2. Theme-level aggregated returns
    ai_ret = compute_theme_returns(ai_etf_ret, method=aggregation_method)
    bc_ret = compute_theme_returns(bc_etf_ret, method=aggregation_method)
    ai_ret.name = 'AI'
    bc_ret.name = 'BC'

    # 3. Benchmark returns
    bm_ret = download_benchmark_returns_massive(BENCHMARK_TICKERS, START_DATE, END_DATE)

    # 4. Fama-French factors (5 factors + momentum + RF)
    factors_df = download_ff_factors(START_DATE, END_DATE)

    # 5. FRED conditioning variables
    try:
        cond_df = download_fred_series(FRED_SERIES, START_DATE, END_DATE)
    except Exception as exc:
        log_implementation_decision(
            LOG_PATH,
            "FRED download FAILED",
            f"Error: {exc}  →  conditioning variables will be empty.",
        )
        cond_df = pd.DataFrame()

    # 6. Combined returns DataFrame (AI + BC + benchmarks)
    returns_df = pd.concat([ai_ret, bc_ret, bm_ret], axis=1)
    returns_df.index.name = 'Date'

    # 7. Assemble output dictionary
    data: dict = {}

    data['AI'] = ai_ret
    data['BC'] = bc_ret

    for col in bm_ret.columns:
        data[col] = bm_ret[col]

    for col in factors_df.columns:
        data[col] = factors_df[col]

    cond_cols = ['TR3M', 'SLOPE', 'QS', 'DIVYLD']
    for col in cond_cols:
        data[col] = cond_df[col] if (not cond_df.empty and col in cond_df.columns) \
                    else pd.Series(dtype=float, name=col)

    data['ai_etf_returns_df'] = ai_etf_ret
    data['bc_etf_returns_df'] = bc_etf_ret
    data['returns_df']        = returns_df
    data['factors_df']        = factors_df
    data['cond_df']           = cond_df

    # 8. Persist master CSV
    cond_save = (
        cond_df[[c for c in cond_cols if c in cond_df.columns]]
        if not cond_df.empty else pd.DataFrame()
    )
    master_df = pd.concat([returns_df, factors_df, cond_save], axis=1)
    master_path = os.path.join(DATA_DIR, 'master_data.csv')
    master_df.to_csv(master_path)

    log_implementation_decision(
        LOG_PATH,
        "master_data.csv saved",
        f"Shape: {master_df.shape[0]} rows × {master_df.shape[1]} cols  →  {master_path}",
    )

    return data
