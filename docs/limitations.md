# Limitations

This repository is intentionally scoped as a research prototype.

## Synthetic data

The interaction stream is synthetic. It captures useful patterns such as temporal locality, latent affinity, segment structure, and bursty popularity, but it is not a substitute for a real production trace.

## Lightweight model proxy

The prototype uses logistic regression and histogram-based gradient boosting as proxies for representation-quality scoring. It does not train or serve a foundation model. The purpose is to evaluate the offloading policy structure, not to claim foundation-model accuracy.

## Simulated serving costs

Compute cost and latency are simulated constants. Real systems would require measurement of:

- GPU/CPU compute time,
- memory-transfer overhead,
- cache serialization cost,
- network latency,
- multi-tenant contention,
- cache invalidation overhead.

## Bounded cache design

The cache policy is deliberately simple. It ranks likely future pairs using predicted relevance and recent popularity. More advanced systems could use learned cache admission, uncertainty estimates, or reinforcement learning.

## No production claims

The repository does not claim production deployment, third-party adoption, or guaranteed cost savings. It provides a reproducible technical prototype for studying one narrow serving-side idea.
