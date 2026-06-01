"""Visualization helpers for experiment output."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_comparison(metrics: pd.DataFrame, output_dir: str | Path) -> Path:
    """Plot serving metrics for baseline and improved method."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "serving_comparison.png"

    cols = ["mean_compute_cost", "p95_latency_ms", "cache_hit_rate"]
    ax = metrics.set_index("method")[cols].plot(kind="bar", figsize=(9, 5), rot=20)
    ax.set_title("Speculative latent offloading: serving tradeoffs")
    ax.set_ylabel("Metric value")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()
    return plot_path
