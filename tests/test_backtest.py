import numpy as np
import pytest

from random_entry_benchmark.backtest import Bars, ExitRules, run_trade, simulate_trades
from random_entry_benchmark.metrics import summarize


def make_bars(rows, atr=1.0):
    """rows: list of (open, high, low, close); constant ATR."""
    arr = np.array(rows, dtype=float)
    return Bars(
        open=arr[:, 0], high=arr[:, 1], low=arr[:, 2], close=arr[:, 3],
        atr=np.full(len(arr), atr),
    )


RULES = ExitRules(stop_atr=1.0, target_atr=2.0, max_bars=3)


def test_long_hits_target():
    bars = make_bars([(100, 100, 100, 100), (100, 101, 99.5, 101), (101, 102.5, 100.5, 102)])
    t = run_trade(bars, 0, 1, RULES)
    assert t.entry_bar == 1 and t.exit_bar == 2
    assert t.reason == "target"
    assert t.r_multiple == pytest.approx(2.0)


def test_long_stop_first_when_both_touched():
    bars = make_bars([(100, 100, 100, 100), (100, 102.5, 98.5, 100)])
    t = run_trade(bars, 0, 1, RULES)
    assert t.reason == "stop"
    assert t.r_multiple == pytest.approx(-1.0)


def test_gap_through_stop_exits_at_open():
    bars = make_bars([(100, 100, 100, 100), (100, 100.5, 99.5, 100), (97, 97.5, 96, 97)])
    t = run_trade(bars, 0, 1, RULES)
    assert t.reason == "stop" and t.exit_price == 97
    assert t.r_multiple == pytest.approx(-3.0)


def test_time_exit_at_close_of_last_bar():
    rows = [(100, 100, 100, 100)] + [(100, 100.5, 99.5, 100.4)] * 4
    t = run_trade(make_bars(rows), 0, 1, RULES)
    assert t.reason == "time" and t.exit_bar == 3
    assert t.r_multiple == pytest.approx(0.4)


def test_end_of_data():
    rows = [(100, 100, 100, 100), (100, 100.5, 99.5, 100.2)]
    t = run_trade(make_bars(rows), 0, 1, RULES)
    assert t.reason == "end_of_data" and t.exit_bar == 1


def test_short_mirror():
    bars = make_bars([(100, 100, 100, 100), (100, 100.5, 97.5, 98)])
    t = run_trade(bars, 0, -1, RULES)
    assert t.reason == "target"
    assert t.r_multiple == pytest.approx(2.0)


def test_cost_in_r():
    bars = make_bars([(100, 100, 100, 100), (100, 102.5, 99.5, 102)])
    t = run_trade(bars, 0, 1, RULES, cost=0.5)
    assert t.r_multiple == pytest.approx(1.5)


def test_no_trade_without_next_bar_or_atr():
    bars = make_bars([(100, 100, 100, 100)])
    assert run_trade(bars, 0, 1, RULES) is None
    bars = make_bars([(100, 100, 100, 100)] * 3, atr=np.nan)
    assert run_trade(bars, 0, 1, RULES) is None


def test_one_position_at_a_time():
    rows = [(100, 100.5, 99.5, 100)] * 10
    bars = make_bars(rows)
    trades = simulate_trades(bars, [0, 1, 2, 3, 4], 1, RULES)
    # First trade: signal 0, enters 1, time exit at bar 3. Next allowed signal: 3.
    assert [t.signal_bar for t in trades] == [0, 3]


def test_summarize():
    class T:
        def __init__(self, r):
            self.r_multiple = r

    s = summarize([T(2.0), T(-1.0), T(-1.0), T(3.0)])
    assert s["trades"] == 4
    assert s["total_r"] == pytest.approx(3.0)
    assert s["profit_factor"] == pytest.approx(2.5)
    assert s["max_drawdown_r"] == pytest.approx(2.0)
