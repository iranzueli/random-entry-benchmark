"""Bar-by-bar trade simulation shared by the strategy and the random entries.

Both sides go through exactly the same code, so the only difference between
them is *when* they enter. That is the point of the benchmark.

Conventions
-----------
* A signal on bar ``i`` is known at the close of ``i``; the trade enters at
  the open of bar ``i + 1``.
* Stop and target are fixed at entry as multiples of the ATR of bar ``i``.
* If the open of a bar is already beyond the stop or the target (a gap), the
  trade exits at that open.
* If one bar touches both stop and target, the stop is assumed to come first
  (daily bars do not show the path inside the bar, so assume the worst).
* ``max_bars`` counts the entry bar: with ``max_bars=1`` the trade exits at the
  close of the entry bar if neither stop nor target is hit.
* Only one position at a time. A new signal is accepted from the bar on which
  the previous trade exits (it then enters at the next open).
* Results are measured in R: profit divided by the initial risk
  (``stop_atr * ATR``). Costs are a fixed amount in price units per trade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np


@dataclass(frozen=True)
class ExitRules:
    stop_atr: float = 2.0
    target_atr: float = 3.0
    max_bars: int = 10
    atr_period: int = 14

    def __post_init__(self) -> None:
        if self.stop_atr <= 0 or self.target_atr <= 0:
            raise ValueError("stop_atr and target_atr must be positive")
        if self.max_bars < 1:
            raise ValueError("max_bars must be at least 1")
        if self.atr_period < 1:
            raise ValueError("atr_period must be at least 1")


@dataclass(frozen=True)
class Trade:
    signal_bar: int
    entry_bar: int
    exit_bar: int
    entry_price: float
    exit_price: float
    r_multiple: float
    reason: str  # "stop", "target", "time" or "end_of_data"


@dataclass(frozen=True)
class Bars:
    """OHLC + ATR as plain numpy arrays (fast inner loop)."""

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray

    def __len__(self) -> int:
        return len(self.close)

    @classmethod
    def from_frame(cls, df, atr_values) -> "Bars":
        return cls(
            open=np.asarray(df["open"], dtype=float),
            high=np.asarray(df["high"], dtype=float),
            low=np.asarray(df["low"], dtype=float),
            close=np.asarray(df["close"], dtype=float),
            atr=np.asarray(atr_values, dtype=float),
        )


def run_trade(
    bars: Bars,
    signal_bar: int,
    direction: int,
    rules: ExitRules,
    cost: float = 0.0,
) -> Optional[Trade]:
    """Simulate one trade signalled at the close of ``signal_bar``.

    Returns None if the trade cannot be opened (no next bar or no valid ATR).
    """
    if direction not in (1, -1):
        raise ValueError("direction must be 1 (long) or -1 (short)")
    n = len(bars)
    entry_bar = signal_bar + 1
    if signal_bar < 0 or entry_bar >= n:
        return None
    a = bars.atr[signal_bar]
    if not np.isfinite(a) or a <= 0:
        return None

    entry = bars.open[entry_bar]
    risk = rules.stop_atr * a
    stop = entry - direction * risk
    target = entry + direction * rules.target_atr * a
    last_bar = min(entry_bar + rules.max_bars - 1, n - 1)

    exit_price = bars.close[last_bar]
    exit_bar = last_bar
    if last_bar == entry_bar + rules.max_bars - 1:
        reason = "time"
    else:
        reason = "end_of_data"

    for j in range(entry_bar, last_bar + 1):
        o, h, l = bars.open[j], bars.high[j], bars.low[j]
        if direction == 1:
            if o <= stop:
                exit_price, exit_bar, reason = o, j, "stop"
                break
            if o >= target:
                exit_price, exit_bar, reason = o, j, "target"
                break
            if l <= stop:
                exit_price, exit_bar, reason = stop, j, "stop"
                break
            if h >= target:
                exit_price, exit_bar, reason = target, j, "target"
                break
        else:
            if o >= stop:
                exit_price, exit_bar, reason = o, j, "stop"
                break
            if o <= target:
                exit_price, exit_bar, reason = o, j, "target"
                break
            if h >= stop:
                exit_price, exit_bar, reason = stop, j, "stop"
                break
            if l <= target:
                exit_price, exit_bar, reason = target, j, "target"
                break

    r = direction * (exit_price - entry) / risk - cost / risk
    return Trade(
        signal_bar=signal_bar,
        entry_bar=entry_bar,
        exit_bar=exit_bar,
        entry_price=float(entry),
        exit_price=float(exit_price),
        r_multiple=float(r),
        reason=reason,
    )


def simulate_trades(
    bars: Bars,
    signal_bars: Iterable[int],
    direction: int,
    rules: ExitRules,
    cost: float = 0.0,
) -> List[Trade]:
    """Run a list of signals one position at a time (overlapping signals are skipped)."""
    trades: List[Trade] = []
    next_allowed = -1
    for i in sorted(int(b) for b in signal_bars):
        if i < next_allowed:
            continue
        trade = run_trade(bars, i, direction, rules, cost)
        if trade is None:
            continue
        trades.append(trade)
        next_allowed = trade.exit_bar
    return trades
