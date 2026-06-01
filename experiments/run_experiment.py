"""Run the full speculative latent offloading experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.baseline import OnlineFullComputeBaseline
from src.data_generator import SyntheticConfig, generate_synthetic_interactions
from src.evaluation import compare_methods, quality_metrics
from src.model import OffloadConfig, SpeculativeLatentOffloader
from src.preprocessing import add_stream_features, latent_feature_columns, load_or_merge, temporal_train_test_split
from src.visualization import plot_comparison


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("Generating synthetic request stream...")
    requests, users, items = generate_synthetic_interactions(SyntheticConfig())
    df = load_or_merge(requests, users, items)
    df = add_stream_features(df)
    train, test = temporal_train_test_split(df, test_size=0.30)
    features = latent_feature_columns(df)

    print("Training baseline online full-compute proxy...")
    baseline = OnlineFullComputeBaseline().fit(train, features)
    baseline_scores = baseline.predict_proba(test)
    baseline_trace = baseline.serving_trace(test)
    baseline_trace["score"] = baseline_scores

    print("Training speculative latent offloader...")
    offloader = SpeculativeLatentOffloader(OffloadConfig()).fit(train, features)
    improved_trace = offloader.serving_trace(train, test)

    quality = pd.DataFrame(
        [
            {"method": "online_full_compute", **quality_metrics(test["target"].to_numpy(), baseline_trace["score"].to_numpy())},
            {"method": "speculative_latent_offload", **quality_metrics(test["target"].to_numpy(), improved_trace["score"].to_numpy())},
        ]
    )
    serving = compare_methods(baseline_trace, improved_trace)

    quality.to_csv(output_dir / "quality_metrics.csv", index=False)
    serving.to_csv(output_dir / "serving_metrics.csv", index=False)
    baseline_trace.to_csv(output_dir / "baseline_trace.csv", index=False)
    improved_trace.to_csv(output_dir / "improved_trace.csv", index=False)
    plot_path = plot_comparison(serving, output_dir)

    print("\nQuality metrics")
    print(quality.round(4).to_string(index=False))
    print("\nServing metrics")
    print(serving.round(4).to_string(index=False))
    print(f"\nSaved outputs to: {output_dir}")
    print(f"Saved plot to: {plot_path}")


if __name__ == "__main__":
    main()
