"""Evaluation metrics for recommendation-quality and serving-efficiency tradeoffs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def quality_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute predictive quality metrics."""

    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "log_loss": float(log_loss(y_true, clipped)),
    }


def serving_metrics(trace: pd.DataFrame) -> dict[str, float]:
    """Compute serving-cost metrics from request trace."""

    return {
        "mean_compute_cost": float(trace["compute_cost"].mean()),
        "p50_latency_ms": float(trace["latency_ms"].quantile(0.50)),
        "p95_latency_ms": float(trace["latency_ms"].quantile(0.95)),
        "cache_hit_rate": float(trace["used_cache"].mean()),
    }


def compare_methods(baseline_trace: pd.DataFrame, improved_trace: pd.DataFrame) -> pd.DataFrame:
    """Create a compact comparison table."""

    base = serving_metrics(baseline_trace)
    imp = serving_metrics(improved_trace)
    out = pd.DataFrame([base, imp], index=["online_full_compute", "speculative_latent_offload"])
    out.loc["speculative_latent_offload", "cost_reduction_vs_baseline"] = 1 - imp["mean_compute_cost"] / base["mean_compute_cost"]
    out.loc["online_full_compute", "cost_reduction_vs_baseline"] = 0.0
    out.loc["speculative_latent_offload", "p95_latency_reduction_vs_baseline"] = 1 - imp["p95_latency_ms"] / base["p95_latency_ms"]
    out.loc["online_full_compute", "p95_latency_reduction_vs_baseline"] = 0.0
    return out.reset_index(names="method")
