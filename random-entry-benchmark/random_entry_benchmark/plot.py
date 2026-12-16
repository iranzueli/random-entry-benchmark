"""Histogram of random mean R with the strategy and the 95th percentile marked."""

from __future__ import annotations

import numpy as np

from .benchmark import BenchmarkResult


def plot_mean_r(result: BenchmarkResult, path: str, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = result.random["mean_r"]
    values = values[np.isfinite(values)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=40, color="#9aa5b1", edgecolor="white")
    ax.axvline(result.p95("mean_r"), color="#d9822b", linestyle="--", label="random 95th percentile")
    ax.axvline(result.strategy["mean_r"], color="#2b6cb0", linewidth=2, label="strategy")
    ax.axvline(0.0, color="#444444", linewidth=0.8)
    ax.set_xlabel("mean R per trade")
    ax.set_ylabel("random strategies")
    ax.set_title(title or "Strategy vs random entries")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
