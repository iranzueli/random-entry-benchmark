"""Load OHLC data from a CSV file and, optionally, resample it to a higher timeframe.

Two layouts are recognised:

* a plain CSV with a date column (``date``, ``datetime`` or ``time``) and
  ``open``, ``high``, ``low``, ``close`` columns, in any case;
* the tab-separated file that MetaTrader 5 exports from the History Center /
  Symbols window (``<DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> ...``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

REQUIRED = ("open", "high", "low", "close")
TIMEFRAMES = {"M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}


def _read(path: Union[str, Path]) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()
    if header.startswith("<DATE>"):
        # MetaTrader 5 export: tab separated, date as 2019.07.22, separate time column.
        df = pd.read_csv(path, sep="\t")
        df.columns = [c.strip("<>").lower() for c in df.columns]
        when = df["date"].astype(str)
        if "time" in df.columns:
            when = when + " " + df["time"].astype(str)
        df["date"] = pd.to_datetime(when, format="mixed")
        return df.drop(columns=[c for c in ("time",) if c in df.columns])
    sep = "\t" if header.count("\t") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: str(c).strip().lower() for c in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    date_col = next((c for c in ("date", "datetime", "time") if c in df.columns), None)
    if date_col is None:
        raise ValueError("no date column (expected 'date', 'datetime' or 'time')")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.index.name = "date"
    df = df[list(REQUIRED)].astype(float).dropna()
    df = df[~df.index.duplicated(keep="first")]
    bad = (df["high"] < df[["open", "close"]].max(axis=1)) | (
        df["low"] > df[["open", "close"]].min(axis=1)
    )
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bars have high/low inconsistent with open/close")
    return df


def resample(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate bars to M15, M30, H1, H4 or D1 (bars without data are dropped)."""
    try:
        rule = TIMEFRAMES[timeframe.upper()]
    except KeyError:
        raise ValueError(f"timeframe must be one of {', '.join(TIMEFRAMES)}") from None
    out = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return out.dropna()


def load_csv(path: Union[str, Path], timeframe: Optional[str] = None) -> pd.DataFrame:
    """Read an OHLC CSV into a DataFrame indexed by date, optionally resampled."""
    df = _clean(_read(path))
    return resample(df, timeframe) if timeframe else df
