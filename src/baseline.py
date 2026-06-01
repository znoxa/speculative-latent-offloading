"""Baseline serving policy.

The baseline assumes every request computes the full pair representation online.
It preserves model quality but pays the full serving cost and latency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class OnlineFullComputeBaseline:
    """A lightweight proxy for foundation-model full latent computation."""

    def __init__(self, compute_cost: float = 1.0, latency_ms: float = 120.0):
        self.compute_cost = compute_cost
        self.latency_ms = latency_ms
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=7),
        )

    def fit(self, train: pd.DataFrame, feature_cols: list[str]) -> "OnlineFullComputeBaseline":
        self.feature_cols = feature_cols
        self.model.fit(train[feature_cols], train["target"])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.feature_cols])[:, 1]

    def serving_trace(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["request_id", "user_id", "item_id", "target"]].copy()
        out["used_cache"] = False
        out["compute_cost"] = self.compute_cost
        out["latency_ms"] = self.latency_ms
        out["offload_decision"] = "online_full_compute"
        return out
