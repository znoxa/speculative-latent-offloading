"""Synthetic workload generator for speculative latent offloading experiments.

The generator creates a small user-item interaction stream with hidden user/item
preferences, temporal locality, and bursty demand. It is intentionally lightweight
so the repository can run on a normal laptop without deep learning frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    """Configuration for synthetic recommendation-inference requests."""

    n_users: int = 800
    n_items: int = 1200
    n_requests: int = 18000
    latent_dim: int = 16
    n_segments: int = 5
    seed: int = 42


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / exp.sum()


def generate_synthetic_interactions(config: SyntheticConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate requests, user features, and item features.

    Returns
    -------
    requests:
        One row per inference request. The target indicates whether the item was
        relevant/clicked in the synthetic environment.
    users:
        User-level metadata and latent preference vectors.
    items:
        Item-level metadata and latent representation vectors.
    """

    rng = np.random.default_rng(config.seed)

    user_segments = rng.integers(0, config.n_segments, size=config.n_users)
    item_segments = rng.integers(0, config.n_segments, size=config.n_items)

    segment_centers = rng.normal(0, 1.0, size=(config.n_segments, config.latent_dim))
    user_latents = segment_centers[user_segments] + rng.normal(0, 0.55, size=(config.n_users, config.latent_dim))
    item_latents = segment_centers[item_segments] + rng.normal(0, 0.65, size=(config.n_items, config.latent_dim))

    user_activity = rng.gamma(shape=1.7, scale=1.0, size=config.n_users)
    user_probs = user_activity / user_activity.sum()

    rows = []
    recent_items = rng.integers(0, config.n_items, size=20).tolist()
    for t in range(config.n_requests):
        user_id = int(rng.choice(config.n_users, p=user_probs))
        segment = user_segments[user_id]

        # Time-varying burst probability simulates topic popularity waves.
        burst_strength = 0.15 + 0.25 * (np.sin(t / 650.0) + 1) / 2
        if rng.random() < burst_strength and recent_items:
            item_id = int(rng.choice(recent_items[-30:]))
        else:
            candidate_items = np.where(item_segments == segment)[0]
            if rng.random() < 0.72 and len(candidate_items) > 0:
                item_id = int(rng.choice(candidate_items))
            else:
                item_id = int(rng.integers(0, config.n_items))

        # Synthetic relevance combines latent affinity and mild recency bias.
        affinity = np.dot(user_latents[user_id], item_latents[item_id]) / np.sqrt(config.latent_dim)
        repeat_bonus = 0.35 if item_id in recent_items[-15:] else 0.0
        logit = affinity + repeat_bonus - 0.3
        click_prob = 1 / (1 + np.exp(-logit))
        target = int(rng.random() < click_prob)

        rows.append(
            {
                "request_id": t,
                "time_step": t,
                "user_id": user_id,
                "item_id": item_id,
                "user_segment": int(segment),
                "item_segment": int(item_segments[item_id]),
                "target": target,
            }
        )
        recent_items.append(item_id)

    requests = pd.DataFrame(rows)
    users = pd.DataFrame({"user_id": np.arange(config.n_users), "user_segment": user_segments})
    items = pd.DataFrame({"item_id": np.arange(config.n_items), "item_segment": item_segments})

    for k in range(config.latent_dim):
        users[f"u_latent_{k}"] = user_latents[:, k]
        items[f"i_latent_{k}"] = item_latents[:, k]

    return requests, users, items


def save_dataset(output_dir: str | Path = "data", config: SyntheticConfig | None = None) -> None:
    """Generate and save synthetic CSV files."""

    config = config or SyntheticConfig()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    requests, users, items = generate_synthetic_interactions(config)
    requests.to_csv(output / "requests.csv", index=False)
    users.to_csv(output / "users.csv", index=False)
    items.to_csv(output / "items.csv", index=False)


if __name__ == "__main__":
    save_dataset()
