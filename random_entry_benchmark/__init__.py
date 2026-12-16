"""Random-entry benchmark: does a trading rule beat random entries with the same exits?"""

from .backtest import ExitRules, Trade, simulate_trades
from .benchmark import BenchmarkResult, run_benchmark
from .metrics import summarize

__all__ = [
    "ExitRules",
    "Trade",
    "simulate_trades",
    "BenchmarkResult",
    "run_benchmark",
    "summarize",
]

__version__ = "0.1.0"
