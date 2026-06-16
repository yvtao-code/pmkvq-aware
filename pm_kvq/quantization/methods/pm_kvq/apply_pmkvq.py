from pm_kvq.quantization.methods.pm_kvq.progressive.apply_progressive import apply_progressive
from pm_kvq.quantization.methods.pm_kvq.smoothattention.apply_smoothattention import apply_smoothattention_rep


def apply_fake_pmkvq(model, **kwargs):
    _apply_pmkvq(model, **kwargs)


def apply_real_pmkvq(model, **kwargs):
    # The packed-cache backend in this workspace is incomplete; keep the same
    # PM-KVQ math and run it through the stable fake-quant DynamicCache path.
    _apply_pmkvq(model, **kwargs)


def _apply_pmkvq(
    model,
    rep_scales=None,
    kv_budgets=None,
    kv_budget=None,
    budget_scale=None,
    n_sink_token=1,
    n_sink_token_bits=16,
    n_window_token=128,
    n_window_token_bits=16,
    n_init_kv_bits=16,
    progressive_policy="importance",
    revisit_weight=1.0,
    revisit_threshold=0.01,
    attention_ema_decay=0.9,
    entropy_threshold=3.0,
    adaptive_entropy=False,
    entropy_std_alpha=1.5,
    entropy_min_threshold=0.5,
    entropy_ema_decay=0.95,
    entropy_warmup_steps=16,
    shrink_fraction_low_uncertainty=0.05,
    shrink_fraction_high_uncertainty=0.01,
    min_shrink_tokens=1,
    max_shrink_tokens=0,
    single_step_shrink_cooldown=False,
    min_k_bits=4,
    min_v_bits=4,
    max_kv_bit_gap=1,
    importance_block_size=32,
    anchor_keep_ratio=0.0,
    anchor_min_k_bits=8,
    anchor_min_v_bits=8,
    n_protected_prompt_tokens=-1,
    n_protected_generated_tokens=None,
    protection_budget_threshold=0.1,
    low_budget_protected_generated_tokens=256,
    high_budget_protected_generated_tokens=128,
    generated_protection_mode="soft",
    generated_protection_scope="prefix",
    generated_protection_keep_ratio=0.25,
    generated_protection_prefix_blocks=2,
    generated_protection_min_blocks=1,
    generated_protection_max_blocks=0,
    generated_protection_min_k_bits=8,
    generated_protection_min_v_bits=8,
    force_eager_attention=True,
    budget_tolerance_mb=0.01,
    pmkvq_track_stats=False,
    **unused_kwargs,
):
    if kv_budgets is None:
        kv_budgets = kv_budget
    if kv_budgets is None:
        kv_budgets = getattr(model.config, "kv_budgets_path", None)

    n_protected_generated_tokens = _resolve_protected_generated_tokens(
        n_protected_generated_tokens=n_protected_generated_tokens,
        budget_scale=budget_scale,
        protection_budget_threshold=protection_budget_threshold,
        low_budget_protected_generated_tokens=low_budget_protected_generated_tokens,
        high_budget_protected_generated_tokens=high_budget_protected_generated_tokens,
    )

    if rep_scales is not None and not getattr(model, "pm_kvq_rep_scales_applied", False):
        apply_smoothattention_rep(model, rep_scales=rep_scales)
        model.pm_kvq_rep_scales_applied = True

    apply_progressive(
        model,
        kv_budgets=kv_budgets,
        n_sink_token=n_sink_token,
        n_sink_token_bits=n_sink_token_bits,
        n_window_token=n_window_token,
        n_window_token_bits=n_window_token_bits,
        n_init_kv_bits=n_init_kv_bits,
        progressive_policy=progressive_policy,
        revisit_weight=revisit_weight,
        revisit_threshold=revisit_threshold,
        attention_ema_decay=attention_ema_decay,
        entropy_threshold=entropy_threshold,
        adaptive_entropy=adaptive_entropy,
        entropy_std_alpha=entropy_std_alpha,
        entropy_min_threshold=entropy_min_threshold,
        entropy_ema_decay=entropy_ema_decay,
        entropy_warmup_steps=entropy_warmup_steps,
        shrink_fraction_low_uncertainty=shrink_fraction_low_uncertainty,
        shrink_fraction_high_uncertainty=shrink_fraction_high_uncertainty,
        min_shrink_tokens=min_shrink_tokens,
        max_shrink_tokens=max_shrink_tokens,
        single_step_shrink_cooldown=single_step_shrink_cooldown,
        min_k_bits=min_k_bits,
        min_v_bits=min_v_bits,
        max_kv_bit_gap=max_kv_bit_gap,
        importance_block_size=importance_block_size,
        anchor_keep_ratio=anchor_keep_ratio,
        anchor_min_k_bits=anchor_min_k_bits,
        anchor_min_v_bits=anchor_min_v_bits,
        n_protected_prompt_tokens=n_protected_prompt_tokens,
        n_protected_generated_tokens=n_protected_generated_tokens,
        budget_scale=budget_scale,
        protection_budget_threshold=protection_budget_threshold,
        low_budget_protected_generated_tokens=low_budget_protected_generated_tokens,
        high_budget_protected_generated_tokens=high_budget_protected_generated_tokens,
        generated_protection_mode=generated_protection_mode,
        generated_protection_scope=generated_protection_scope,
        generated_protection_keep_ratio=generated_protection_keep_ratio,
        generated_protection_prefix_blocks=generated_protection_prefix_blocks,
        generated_protection_min_blocks=generated_protection_min_blocks,
        generated_protection_max_blocks=generated_protection_max_blocks,
        generated_protection_min_k_bits=generated_protection_min_k_bits,
        generated_protection_min_v_bits=generated_protection_min_v_bits,
        force_eager_attention=force_eager_attention,
        budget_tolerance_mb=budget_tolerance_mb,
        pmkvq_track_stats=pmkvq_track_stats,
    )


def _resolve_protected_generated_tokens(
    n_protected_generated_tokens,
    budget_scale,
    protection_budget_threshold,
    low_budget_protected_generated_tokens,
    high_budget_protected_generated_tokens,
):
    if n_protected_generated_tokens is not None:
        return int(n_protected_generated_tokens)

    if budget_scale is None:
        return int(high_budget_protected_generated_tokens)

    if float(budget_scale) < float(protection_budget_threshold):
        return int(low_budget_protected_generated_tokens)

    return int(high_budget_protected_generated_tokens)
