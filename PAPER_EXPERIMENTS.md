# Paper Experiment Protocol

## Fixed Main Method

The main comparison reuses the same PM-KVQ representation scales and scaled
per-layer KV budgets for both methods.

PM-KVQ baseline:

- Progressive policy: time
- Minimum K/V bits: 2/2
- Sink token: 1 token at 16 bits
- Recent window: 128 tokens at 16 bits

Importance-aware method:

- Progressive policy: importance
- Prompt: protected
- Generated candidate prefix: first 256 generated tokens
- Importance block size: 32 tokens
- Soft-protected blocks: top 25% by importance
- Soft-protection K/V floor: 8/8 bits
- Global minimum K/V bits: 4/4
- Maximum K/V bit-level gap: 1
- Importance signal: attention EMA plus revisit frequency

The fixed runner is `scripts/run_pmkvq_paper_suite.py`. It always passes the
configuration above to `scripts/smoke_pmkvq_compare.py`.

## Formal AIME 2024 Run

Run all 30 AIME 2024 questions with seeds 0, 1, and 2. Two servers can split
the seeds without changing the experiment definition.

Server 1:

```bash
PYTHONPATH=. python scripts/run_pmkvq_paper_suite.py \
  --model_path /root/autodl-tmp/DeepSeek-R1-Distill-Llama-8B \
  --output_dir /root/autodl-tmp/output/paper_final \
  --rep_scales /root/autodl-tmp/rep_scales_results.pt \
  --kv_budgets /root/autodl-tmp/memory_allocation.pt \
  --seeds 0,1 \
  --trust_remote_code
```

Server 2:

```bash
PYTHONPATH=. python scripts/run_pmkvq_paper_suite.py \
  --model_path /root/autodl-tmp/DeepSeek-R1-Distill-Llama-8B \
  --output_dir /root/autodl-tmp/output/paper_final \
  --rep_scales /root/autodl-tmp/rep_scales_results.pt \
  --kv_budgets /root/autodl-tmp/memory_allocation.pt \
  --seeds 2 \
  --trust_remote_code
```

The runner enables `--resume`. Re-run the same command after a disconnect; an
existing response with the same question id and seed is skipped. Outputs are
saved with atomic file replacement, and records whose response starts with
`Error:` are retried instead of treated as complete.

## Aggregate Results

Copy all seed summary files into one directory, then run:

```bash
PYTHONPATH=. python scripts/aggregate_pmkvq_paper_results.py \
  --glob '/root/autodl-tmp/output/paper_final/*_summary.json' \
  --output_path /root/autodl-tmp/output/paper_final/aime2024_scale085_aggregate.json
```

The aggregator reports mean and standard deviation across seeds, pooled
accuracy, paired per-question wins and losses, truncation, and an exact
McNemar test.

## Claim Boundary

The supported main claim is:

> At the same PM-KVQ per-layer budget upper bounds, importance-aware
> scheduling uses the available budget more effectively and can improve
> Long-CoT accuracy.

The fake backend tracks logical KV allocation. It does not establish lower
actual GPU memory use, especially because the importance-aware method keeps
additional importance state and requests attention information. Report its
runtime and state overhead honestly.

Do not claim an uncertainty-gating benefit until a dedicated ablation shows
that the gate triggers often enough and contributes to accuracy.
