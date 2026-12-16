"""Example entry rules, taken from public trading literature.

They are here only to show how the benchmark works. They are not
recommendations and they are not tuned. To test your own rule, write a
function that returns a boolean Series (True on the bars where the rule
signals, known at the close of that bar) and pass it to the benchmark.
"""

from __future__ import annotations

import pandas as pd

from .indicators import rsi, sma


def rsi2_pullback(df: pd.DataFrame, trend: int = 200, period: int = 2, level: float = 10.0) -> pd.Series:
    """Long when the close is above its long SMA and a short RSI is oversold.

    A widely published short-term pullback rule (popularised by Larry Connors).
    """
    signal = (df["close"] > sma(df["close"], trend)) & (rsi(df["close"], period) < level)
    return signal.fillna(False)


def sma_cross_up(df: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.Series:
    """Long on the bar where the fast SMA crosses above the slow SMA."""
    f, s = sma(df["close"], fast), sma(df["close"], slow)
    signal = (f > s) & (f.shift(1) <= s.shift(1))
    return signal.fillna(False)


STRATEGIES = {
    "rsi2_pullback": rsi2_pullback,
    "sma_cross_up": sma_cross_up,
}

# Bars each rule needs before it can signal. The random entries start at the
# same bar, so both sides are compared over exactly the same period.
WARMUP = {
    "rsi2_pullback": 200,
    "sma_cross_up": 200,
}
