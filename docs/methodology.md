# Methodology

## Objective

The goal is to evaluate a narrow serving strategy for large recommendation and generative-ranking systems: speculative precomputation and offloading of segment-conditioned user-item latent interaction representations.

The project does not attempt to reproduce a full foundation model. Instead, it isolates a practical systems question: given a stream of user-item requests, can a small precomputed latent cache reduce average serving cost while keeping predictive quality close to a full online-computation baseline?

## Synthetic data design

The generator creates:

- users with latent preference vectors,
- items with latent representation vectors,
- segment-level structure,
- bursty item popularity,
- temporal locality,
- binary relevance outcomes.

The synthetic stream is useful because it creates a controlled setting where speculative caching can succeed or fail depending on whether future requests are predictable.

## Baseline method

The baseline is `OnlineFullComputeBaseline`. It trains a logistic regression model on merged user/item latent features and causal stream features. At serving time, every request is treated as requiring full online computation.

This baseline is intentionally conservative:

- it has no cache hit or miss behavior,
- it pays full simulated compute cost for every request,
- it provides a quality reference point for the improved policy.

## Improved method

The improved method is `SpeculativeLatentOffloader`. It trains a lightweight gradient-boosted classifier and periodically builds a cache of likely future user-item pairs.

The cache selection score combines:

1. predicted relevance,
2. recent item popularity,
3. recent user activity,
4. configurable weights,
5. a fixed cache budget.

During serving:

- if a request is in the speculative cache, the system uses the precomputed score and lower simulated cost;
- if a request is not in cache, the system falls back to online inference;
- this fallback design avoids relying entirely on speculation.

## Evaluation protocol

The experiment uses a temporal train-test split. Earlier requests train the models, and later requests simulate online serving. This is more realistic than a random split because request streams are time-dependent.

The evaluation reports:

- ROC-AUC,
- average precision,
- log loss,
- mean compute cost,
- P50 latency,
- P95 latency,
- cache hit rate,
- cost reduction compared with full online computation.

## Reproducibility

The full experiment can be reproduced with:

```bash
python experiments/run_experiment.py
```

All random generation uses fixed seeds. The repository avoids heavyweight libraries so the experiment can run within a few minutes on a standard laptop.
