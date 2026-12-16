"""Compare a strategy with random entries that share its exits, direction and period.

Why this test
-------------
A rule can look profitable only because the market drifted in its direction:
in a rising market, random long entries also make money. So "the strategy is
profitable" is not enough. The question is whether its *entries* add something
that random entries with the same exits, direction, period and trade frequency
do not.

How it works
------------
1. Run the strategy and count its trades (n).
2. Simulate many random strategies. Each one walks through the same period
   bar by bar and, when flat, enters with probability q. q is calibrated so
   that random strategies make about n trades on average.
3. Every random trade uses the same exit rules, direction and costs as the
   strategy, through the same simulation code.
4. The strategy passes if its mean R per trade beats the 95th percentile of
   the random distribution (mean R does not depend on the number of trades,
   which varies a little from one random run to another).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np

from .backtest import Bars, ExitRules, Trade, run_trade, simulate_trades
from .metrics import summarize

METRICS = ("trades", "total_r", "mean_r", "win_rate", "profit_factor", "max_drawdown_r")


def random_trades(
    bars: Bars,
    first_bar: int,
    last_bar: int,
    q: float,
    direction: int,
    rules: ExitRules,
    cost: float,
    rng: np.random.Generator,
) -> List[Trade]:
    """One random strategy: when flat, enter on bar i with probability q."""
    draws = rng.random(last_bar + 1)
    trades: List[Trade] = []
    i = first_bar
    while i <= last_bar:
        if draws[i] < q:
            trade = run_trade(bars, i, direction, rules, cost)
            if trade is not None:
                trades.append(trade)
                # A new entry is allowed from the exit bar (as for the strategy).
                # Its draw has not been used yet, so it is still an independent coin.
                i = trade.exit_bar
                continue
        i += 1
    return trades


def calibrate_q(
    bars: Bars,
    first_bar: int,
    last_bar: int,
    target_trades: int,
    direction: int,
    rules: ExitRules,
    cost: float,
    rng: np.random.Generator,
    pilot_runs: int = 100,
    rounds: int = 5,
) -> float:
    """Find the entry probability that gives about `target_trades` per random run."""
    span = max(1, last_bar - first_bar + 1)
    q = min(1.0, target_trades / span)
    for _ in range(rounds):
        counts = [
            len(random_trades(bars, first_bar, last_bar, q, direction, rules, cost, rng))
            for _ in range(pilot_runs)
        ]
        mean_count = float(np.mean(counts))
        if mean_count <= 0:
            q = min(1.0, q * 2.0)
            continue
        q = float(np.clip(q * target_trades / mean_count, 1e-6, 1.0))
    return q


@dataclass
class BenchmarkResult:
    strategy: Dict[str, float]
    random: Dict[str, np.ndarray]
    q: float
    simulations: int
    strategy_trades: List[Trade] = field(repr=False, default_factory=list)

    def percentile(self, metric: str) -> float:
        """Share of random runs (in %) that the strategy beats on `metric`."""
        values = self.random[metric]
        values = values[np.isfinite(values)]
        if values.size == 0:
            return float("nan")
        return float((values < self.strategy[metric]).mean() * 100.0)

    def p95(self, metric: str) -> float:
        values = self.random[metric]
        values = values[np.isfinite(values)]
        return float(np.percentile(values, 95)) if values.size else float("nan")

    @property
    def passed(self) -> bool:
        return self.strategy["mean_r"] > self.p95("mean_r")


def run_benchmark(
    bars: Bars,
    strategy_signal_bars: Iterable[int],
    direction: int,
    rules: ExitRules,
    first_bar: int,
    last_bar: int,
    cost: float = 0.0,
    simulations: int = 1000,
    seed: Optional[int] = 42,
) -> BenchmarkResult:
    """Run the strategy and `simulations` random strategies over bars first_bar..last_bar.

    `last_bar` is the last bar on which a signal may occur (the trade enters on
    the next bar). Signals outside the window are ignored.
    """
    if not 0 <= first_bar <= last_bar < len(bars) - 1:
        raise ValueError("need 0 <= first_bar <= last_bar < len(bars) - 1")
    signals = [b for b in strategy_signal_bars if first_bar <= b <= last_bar]
    strategy_trades = simulate_trades(bars, signals, direction, rules, cost)
    if not strategy_trades:
        raise ValueError("the strategy makes no trades in this period")
    strategy_stats = summarize(strategy_trades)

    rng = np.random.default_rng(seed)
    q = calibrate_q(
        bars, first_bar, last_bar, len(strategy_trades), direction, rules, cost, rng
    )
    random_stats = {m: np.empty(simulations, dtype=float) for m in METRICS}
    for k in range(simulations):
        stats = summarize(
            random_trades(bars, first_bar, last_bar, q, direction, rules, cost, rng)
        )
        for m in METRICS:
            random_stats[m][k] = stats[m]

    return BenchmarkResult(
        strategy=strategy_stats,
        random=random_stats,
        q=q,
        simulations=simulations,
        strategy_trades=strategy_trades,
    )
