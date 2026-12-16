"""Indicators used by the exit rules and the example strategy (Wilder smoothing)."""

from __future__ import annotations

import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average; NaN until `period` values are available."""
    return series.rolling(period, min_periods=period).mean()


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Relative Strength Index with Wilder's smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # No losses in the window: RSI is 100 by definition.
    out = out.where(avg_loss != 0.0, 100.0)
    return out.where(avg_gain.notna())


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Average True Range with Wilder's smoothing. Needs high, low and close columns."""
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
