import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_generator import SyntheticConfig, generate_synthetic_interactions
from src.preprocessing import add_stream_features, latent_feature_columns, load_or_merge, temporal_train_test_split
from src.model import OffloadConfig, SpeculativeLatentOffloader


def test_synthetic_pipeline_runs():
    requests, users, items = generate_synthetic_interactions(
        SyntheticConfig(n_users=40, n_items=60, n_requests=400, latent_dim=6, seed=1)
    )
    df = add_stream_features(load_or_merge(requests, users, items))
    train, test = temporal_train_test_split(df, test_size=0.25)
    features = latent_feature_columns(df)
    model = SpeculativeLatentOffloader(OffloadConfig(cache_budget=50, refresh_interval=100)).fit(train, features)
    trace = model.serving_trace(train, test)
    assert len(trace) == len(test)
    assert trace["compute_cost"].mean() <= 1.0
    assert set(["score", "used_cache", "latency_ms"]).issubset(trace.columns)
