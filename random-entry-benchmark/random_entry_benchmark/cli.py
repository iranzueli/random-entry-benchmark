"""Command line: python -m random_entry_benchmark --csv data.csv --timeframe D1 --strategy rsi2_pullback"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

from .backtest import Bars, ExitRules
from .benchmark import METRICS, run_benchmark
from .data import load_csv
from .indicators import atr
from .strategies import STRATEGIES, WARMUP


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="random_entry_benchmark",
        description="Compare a rule-based strategy with random entries that share its exits.",
    )
    p.add_argument("--csv", required=True,
                   help="OHLC CSV (date, open, high, low, close) or a MetaTrader 5 export")
    p.add_argument("--timeframe", choices=("M15", "M30", "H1", "H4", "D1"),
                   help="resample the data to this timeframe first")
    p.add_argument("--strategy", choices=sorted(STRATEGIES), default="rsi2_pullback")
    p.add_argument("--direction", choices=("long", "short"), default="long")
    p.add_argument("--start", help="first signal date (YYYY-MM-DD)")
    p.add_argument("--end", help="last signal date (YYYY-MM-DD)")
    p.add_argument("--stop-atr", type=float, default=2.0)
    p.add_argument("--target-atr", type=float, default=3.0)
    p.add_argument("--max-bars", type=int, default=10)
    p.add_argument("--atr-period", type=int, default=14)
    p.add_argument("--cost", type=float, default=0.0, help="round-trip cost per trade, in price units")
    p.add_argument("--sims", type=int, default=1000, help="number of random strategies")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot", metavar="PNG", help="save a histogram of the random mean R")
    p.add_argument("--json", metavar="FILE", help="save the results as JSON")
    return p


def _fmt(x: float) -> str:
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if not np.isfinite(x):
        return "inf" if x > 0 else "n/a"
    return f"{x:.3f}"


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    df = load_csv(args.csv, args.timeframe)
    rules = ExitRules(args.stop_atr, args.target_atr, args.max_bars, args.atr_period)
    atr_values = atr(df, rules.atr_period)
    bars = Bars.from_frame(df, atr_values)

    valid = np.flatnonzero(np.isfinite(bars.atr))
    first_bar = int(valid[0]) if valid.size else 0
    first_bar = max(first_bar, WARMUP.get(args.strategy, 0))
    last_bar = len(bars) - 2
    if args.start:
        first_bar = max(first_bar, int(df.index.searchsorted(pd.Timestamp(args.start))))
    if args.end:
        last_bar = min(last_bar, int(df.index.searchsorted(pd.Timestamp(args.end), side="right")) - 1)
    if first_bar > last_bar:
        print("Empty period: check --start and --end.", file=sys.stderr)
        return 2

    signal = STRATEGIES[args.strategy](df)
    signal_bars = np.flatnonzero(signal.to_numpy())
    direction = 1 if args.direction == "long" else -1

    result = run_benchmark(
        bars, signal_bars, direction, rules, first_bar, last_bar,
        cost=args.cost, simulations=args.sims, seed=args.seed,
    )

    start, end = df.index[first_bar].date(), df.index[last_bar].date()
    print(f"Data: {start} to {end} ({last_bar - first_bar + 1} bars)")
    print(f"Strategy: {args.strategy}, {args.direction}; exits: stop {rules.stop_atr} ATR, "
          f"target {rules.target_atr} ATR, max {rules.max_bars} bars; cost {args.cost}")
    print(f"Random strategies: {result.simulations} (entry probability {result.q:.4f} per bar)\n")
    print(f"{'metric':<16}{'strategy':>10}{'random p50':>12}{'random p95':>12}{'beats %':>9}")
    for m in METRICS:
        values = result.random[m]
        values = values[np.isfinite(values)]
        p50 = float(np.percentile(values, 50)) if values.size else float("nan")
        print(f"{m:<16}{_fmt(result.strategy[m]):>10}{_fmt(p50):>12}"
              f"{_fmt(result.p95(m)):>12}{_fmt(result.percentile(m)):>9}")
    verdict = "PASSED" if result.passed else "NOT PASSED"
    print(f"\nVerdict: {verdict} (mean R per trade must beat the 95th percentile of random entries)")

    if args.json:
        payload = {
            "strategy": result.strategy,
            "random_p95": {m: result.p95(m) for m in METRICS},
            "beats_percent": {m: result.percentile(m) for m in METRICS},
            "q": result.q,
            "simulations": result.simulations,
            "passed": result.passed,
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=float)

    if args.plot:
        from .plot import plot_mean_r

        plot_mean_r(result, args.plot, title=f"{args.strategy} vs random entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
