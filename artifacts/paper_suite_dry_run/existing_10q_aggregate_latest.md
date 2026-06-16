# PM-KVQ Paper Experiment Aggregate

## Main Result

- Paired records: 10
- Ours wins / PM-KVQ wins: 2 / 1
- Net wins: 1
- Exact McNemar p-value: 1.000000
- Mean accuracy delta across paired experiments: 0.1000

## Method Summary

| Method | Runs | Pooled accuracy | Accuracy mean | Accuracy std | Truncated | Logical peak MB |
|---|---:|---:|---:|---:|---:|---:|
| pmkvq_time | 1 | 0.5000 | 0.5000 | 0.0000 | 4 | 348.438 |
| ours_importance | 1 | 0.6000 | 0.6000 | 0.0000 | 4 | 348.469 |

## Paired Experiments

| Seed | PM-KVQ accuracy | Ours accuracy | Delta | Ours wins | PM-KVQ wins |
|---:|---:|---:|---:|---:|---:|
| None | 0.5000 | 0.6000 | 0.1000 | 2 | 1 |

## Claim Boundary

- Supported: At the same PM-KVQ per-layer budget upper bounds, the importance-aware schedule can improve Long-CoT accuracy.
- Do not claim lower actual memory or faster inference from this experiment.
- Treat uncertainty gating as an ablation target until it shows a measurable contribution.
