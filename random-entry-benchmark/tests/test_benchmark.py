import numpy as np
import pandas as pd

from random_entry_benchmark.backtest import Bars, ExitRules
from random_entry_benchmark.benchmark import run_benchmark
from random_entry_benchmark.indicators import atr, rsi


def random_walk(n=3000, drift=0.0, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.005, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


RULES = ExitRules(stop_atr=2.0, target_atr=3.0, max_bars=10)


def setup(df):
    a = atr(df, RULES.atr_period)
    bars = Bars.from_frame(df, a)
    first = int(np.flatnonzero(np.isfinite(bars.atr))[0])
    return bars, first, len(bars) - 2


def test_random_trade_count_matches_strategy():
    df = random_walk()
    bars, first, last = setup(df)
    signals = np.arange(first, last, 25)
    res = run_benchmark(bars, signals, 1, RULES, first, last, simulations=200, seed=7)
    target = res.strategy["trades"]
    assert abs(np.mean(res.random["trades"]) - target) < 0.1 * target


def test_reproducible_with_seed():
    df = random_walk()
    bars, first, last = setup(df)
    signals = np.arange(first, last, 30)
    a = run_benchmark(bars, signals, 1, RULES, first, last, simulations=50, seed=3)
    b = run_benchmark(bars, signals, 1, RULES, first, last, simulations=50, seed=3)
    np.testing.assert_array_equal(a.random["mean_r"], b.random["mean_r"])


def test_lookahead_cheat_passes():
    # A "strategy" that knows the next bar closes higher must beat random entries.
    df = random_walk(seed=5)
    bars, first, last = setup(df)
    up_next = np.flatnonzero(np.diff(df["close"].to_numpy()) > 0)
    signals = up_next[(up_next >= first) & (up_next <= last)][::5]
    res = run_benchmark(bars, signals, 1, RULES, first, last, simulations=200, seed=11)
    assert res.passed


def test_random_strategy_usually_fails():
    # Random signals pass only about 5% of the time (measured: 13 of 300 runs);
    # this fixed seed is one that fails, as most do.
    df = random_walk(seed=9)
    bars, first, last = setup(df)
    rng = np.random.default_rng(123)
    signals = np.sort(rng.choice(np.arange(first, last + 1), size=150, replace=False))
    res = run_benchmark(bars, signals, 1, RULES, first, last, simulations=200, seed=13)
    assert not res.passed


def test_rsi_bounds():
    df = random_walk(n=500)
    r = rsi(df["close"], 2).dropna()
    assert ((r >= 0) & (r <= 100)).all()
