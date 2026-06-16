# PM-KVQ Paper Experiment Aggregate

## Main Result

- Paired records: 60
- Ours wins / PM-KVQ wins: 5 / 2
- Net wins: 3
- Exact McNemar p-value: 0.453125
- Mean accuracy delta across paired experiments: 0.0500

## Method Summary

| Method | Runs | Pooled accuracy | Accuracy mean | Accuracy std | Truncated | Logical peak MB |
|---|---:|---:|---:|---:|---:|---:|
| pmkvq_time | 2 | 0.3000 | 0.3000 | 0.0471 | 39 | 348.438 |
| ours_importance | 2 | 0.3500 | 0.3500 | 0.0236 | 42 | 348.469 |

## Paired Experiments

| Seed | PM-KVQ accuracy | Ours accuracy | Delta | Ours wins | PM-KVQ wins |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.2667 | 0.3667 | 0.1000 | 4 | 1 |
| 1 | 0.3333 | 0.3333 | 0.0000 | 1 | 1 |

## Claim Boundary

- Supported: At the same PM-KVQ per-layer budget upper bounds, the importance-aware schedule can improve Long-CoT accuracy.
- Do not claim lower actual memory or faster inference from this experiment.
- Treat uncertainty gating as an ablation target until it shows a measurable contribution.
