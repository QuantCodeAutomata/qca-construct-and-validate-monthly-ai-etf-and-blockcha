import os
from datetime import datetime

import pandas as pd


def align_monthly_series(*series_list, fill_method=None) -> pd.DataFrame:
    """Align multiple pd.Series or DataFrames on common month-end dates.

    Parameters
    ----------
    *series_list : pd.Series | pd.DataFrame
        Any number of Series or DataFrames whose indices are month-end dates.
    fill_method : str or None
        Passed to DataFrame.fillna(method=...) after joining. Default None
        means no gap-filling is applied.

    Returns
    -------
    pd.DataFrame
        Outer-joined frame aligned on the union of all month-end dates with
        columns drawn from the names / column-names of the inputs.
    """
    frames = []
    for obj in series_list:
        if isinstance(obj, pd.Series):
            frames.append(obj.to_frame())
        else:
            frames.append(obj)

    combined = pd.concat(frames, axis=1, join='outer')
    # Snap any within-month dates to month-end; idempotent on already-end dates.
    if hasattr(combined.index, 'normalize'):
        combined.index = combined.index + pd.offsets.MonthEnd(0)
    combined = combined.sort_index()

    if fill_method == 'ffill':
        combined = combined.ffill()
    elif fill_method == 'bfill':
        combined = combined.bfill()
    elif fill_method is not None:
        raise ValueError(
            f"Unsupported fill_method '{fill_method}'. Use 'ffill', 'bfill', or None."
        )

    return combined


def to_month_end_index(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a DataFrame's DatetimeIndex to month-end timestamps.

    Any date within a given month is snapped to the last calendar day of that
    month using ``pd.offsets.MonthEnd(0)``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Same data with the index replaced by month-end dates.
    """
    df = df.copy()
    df.index = df.index + pd.offsets.MonthEnd(0)
    return df


def log_implementation_decision(log_path: str, decision: str, details: str) -> None:
    """Append an implementation decision entry to a plain-text log file.

    Creates the file (and any missing parent directories) if it does not yet
    exist.  Each entry is timestamped so the log doubles as an audit trail.

    Parameters
    ----------
    log_path : str
        Absolute or relative path to the log file.
    decision : str
        Short title / label for the decision (e.g. 'Ticker universe choice').
    details : str
        Full explanation, including rationale and any alternatives considered.
    """
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    timestamp = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')
    entry = (
        f"\n{'=' * 72}\n"
        f"[{timestamp}] {decision}\n"
        f"{'-' * 72}\n"
        f"{details}\n"
    )
    with open(log_path, 'a', encoding='utf-8') as fh:
        fh.write(entry)


def validate_no_backfill(df: pd.DataFrame, start_dates: dict) -> bool:
    """Verify that no pre-inception data has been backfilled.

    For each column listed in *start_dates*, every row whose index falls
    *before* the declared inception date must be NaN.  Columns absent from
    *start_dates* are skipped.

    Parameters
    ----------
    df : pd.DataFrame
        Monthly returns DataFrame to validate.
    start_dates : dict
        Mapping of column name -> inception date (str or datetime-like).
        E.g. ``{'AIEQ': '2017-10-18', 'BKCH': '2021-07-20'}``.

    Returns
    -------
    bool
        ``True`` if *no* pre-inception values are present; ``False`` if any
        column contains a non-NaN value before its inception date.
    """
    passed = True
    for col, inception in start_dates.items():
        if col not in df.columns:
            continue
        inception_ts = pd.Timestamp(inception)
        pre_inception = df.loc[df.index < inception_ts, col]
        if pre_inception.notna().any():
            n_bad = int(pre_inception.notna().sum())
            print(
                f"[validate_no_backfill] FAIL: '{col}' has {n_bad} non-NaN "
                f"value(s) before inception {inception_ts.date()}"
            )
            passed = False
    return passed
