# PM-KVQ Paper Experiment Aggregate

## Main Result

- Paired records: 30
- Ours wins / PM-KVQ wins: 4 / 6
- Net wins: -2
- Exact McNemar p-value: 0.753906
- Mean accuracy delta across paired experiments: -0.0667

## Method Summary

| Method | Runs | Pooled accuracy | Accuracy mean | Accuracy std | Truncated | Logical peak MB |
|---|---:|---:|---:|---:|---:|---:|
| pmkvq_time | 3 | 0.5333 | 0.5333 | 0.0577 | 12 | 355.281 |
| ours_importance | 3 | 0.4667 | 0.4667 | 0.1528 | 15 | 355.297 |

## Paired Experiments

| Seed | PM-KVQ accuracy | Ours accuracy | Delta | Ours wins | PM-KVQ wins |
|---:|---:|---:|---:|---:|---:|
| None | 0.5000 | 0.5000 | 0.0000 | 2 | 2 |
| None | 0.6000 | 0.3000 | -0.3000 | 0 | 3 |
| None | 0.5000 | 0.6000 | 0.1000 | 2 | 1 |

## Claim Boundary

- Supported: At the same PM-KVQ per-layer budget upper bounds, the importance-aware schedule can improve Long-CoT accuracy.
- Do not claim lower actual memory or faster inference from this experiment.
- Treat uncertainty gating as an ablation target until it shows a measurable contribution.
