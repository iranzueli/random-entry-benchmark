"""Summary statistics for a list of trades, in R."""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np

from .backtest import Trade


def summarize(trades: Sequence[Trade]) -> Dict[str, float]:
    """Trades, total R, mean R per trade, win rate, profit factor and max drawdown (R)."""
    r = np.array([t.r_multiple for t in trades], dtype=float)
    if r.size == 0:
        return {
            "trades": 0,
            "total_r": 0.0,
            "mean_r": float("nan"),
            "win_rate": float("nan"),
            "profit_factor": float("nan"),
            "max_drawdown_r": 0.0,
        }
    gains = r[r > 0].sum()
    losses = -r[r < 0].sum()
    if losses > 0:
        profit_factor = gains / losses
    else:
        profit_factor = math.inf if gains > 0 else float("nan")
    equity = np.concatenate([[0.0], np.cumsum(r)])
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(r.size),
        "total_r": float(r.sum()),
        "mean_r": float(r.mean()),
        "win_rate": float((r > 0).mean()),
        "profit_factor": float(profit_factor),
        "max_drawdown_r": float(drawdown.max()),
    }
