"""Speculative latent offloading model.

The improved method precomputes latent pair scores for a small set of likely
future user-item interactions. At serving time, cache hits reuse the precomputed
representation score; misses fall back to online computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PairKey = Tuple[int, int]  # (user_segment, item_id) cache key


@dataclass
class OffloadConfig:
    """Serving-cost assumptions for the offloading simulator."""

    cache_budget: int = 2500
    refresh_interval: int = 1200
    offloaded_cost: float = 0.18
    online_cost: float = 1.0
    offloaded_latency_ms: float = 32.0
    online_latency_ms: float = 120.0
    popularity_weight: float = 0.45
    affinity_weight: float = 0.55


class SpeculativeLatentOffloader:
    """Speculatively precompute and offload likely latent representations."""

    def __init__(self, config: OffloadConfig | None = None):
        self.config = config or OffloadConfig()
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=11),
        )

    def fit(self, train: pd.DataFrame, feature_cols: list[str]) -> "SpeculativeLatentOffloader":
        self.feature_cols = feature_cols
        self.model.fit(train[feature_cols], train["target"])
        self.user_cols = [c for c in feature_cols if c.startswith("u_latent_")]
        self.item_cols = [c for c in feature_cols if c.startswith("i_latent_")]
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.feature_cols])[:, 1]

    def _build_cache(self, history: pd.DataFrame, candidate_df: pd.DataFrame) -> Dict[PairKey, float]:
        """Select likely near-future pairs using only past request history.

        The simulator deliberately avoids peeking at future requests. Candidate
        pairs are drawn from recently observed interactions, which rewards
        temporal locality but still produces realistic cache misses.
        """

        cfg = self.config
        recent = history.tail(cfg.refresh_interval * 2)
        item_pop = recent["item_id"].value_counts(normalize=True).to_dict()
        user_activity = recent["user_id"].value_counts(normalize=True).to_dict()

        candidates = recent[["user_segment", "item_id"] + self.feature_cols].drop_duplicates(["user_segment", "item_id"], keep="last")
        candidates = candidates.copy()
        model_score = self.predict_proba(candidates)
        candidates["model_score"] = model_score
        candidates["pop_score"] = candidates["item_id"].map(item_pop).fillna(0)
        candidates["spec_score"] = cfg.affinity_weight * candidates["model_score"] + cfg.popularity_weight * candidates["pop_score"]
        chosen = candidates.nlargest(min(cfg.cache_budget, len(candidates)), "spec_score")
        return {(int(r.user_segment), int(r.item_id)): float(r.model_score) for r in chosen.itertuples()}

    def serving_trace(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        """Simulate online serving with periodic speculative cache refreshes."""

        cfg = self.config
        history = train.copy()
        rows = []
        cache: Dict[PairKey, float] = {}
        fallback_scores = self.predict_proba(test)

        for local_idx, (idx, row) in enumerate(test.iterrows()):
            if local_idx % cfg.refresh_interval == 0:
                cache = self._build_cache(history, test.iloc[0:0])

            key = (int(row.user_segment), int(row.item_id))
            hit = key in cache
            rows.append(
                {
                    "request_id": int(row.request_id),
                    "user_id": int(row.user_id),
                    "item_id": int(row.item_id),
                    "target": int(row.target),
                    "score": cache[key] if hit else float(fallback_scores[local_idx]),
                    "used_cache": bool(hit),
                    "compute_cost": cfg.offloaded_cost if hit else cfg.online_cost,
                    "latency_ms": cfg.offloaded_latency_ms if hit else cfg.online_latency_ms,
                    "offload_decision": "speculative_cache_hit" if hit else "online_fallback",
                }
            )
            history = pd.concat([history, row.to_frame().T], ignore_index=True)

        return pd.DataFrame(rows)
