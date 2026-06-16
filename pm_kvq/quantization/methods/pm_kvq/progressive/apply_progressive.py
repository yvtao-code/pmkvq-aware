from types import MethodType

import torch

from pm_kvq.quantization.methods.pm_kvq.progressive import PROGRESSIVE_ATTENTION_FORWARD
from pm_kvq.quantization.methods.pm_kvq.progressive.importance_schedule import (
    PMKVQEntropyLogitsProcessor,
    reset_entropy_state,
    wrap_model_forward_for_entropy,
)
from pm_kvq.utils.modeling_utils import get_model_type, get_llm_layers


def apply_progressive(
    model,
    kv_budgets,
    n_sink_token,
    n_sink_token_bits,
    n_window_token,
    n_window_token_bits,
    n_init_kv_bits,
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
    budget_scale=None,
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
):
    model_type = get_model_type(model)
    layers = get_llm_layers(model)
    kv_budgets = _normalize_kv_budgets(kv_budgets, len(layers))
    n_protected_generated_tokens = _resolve_protected_generated_tokens(
        n_protected_generated_tokens=n_protected_generated_tokens,
        budget_scale=budget_scale,
        protection_budget_threshold=protection_budget_threshold,
        low_budget_protected_generated_tokens=low_budget_protected_generated_tokens,
        high_budget_protected_generated_tokens=high_budget_protected_generated_tokens,
    )
    if force_eager_attention and hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"

    model.pm_kvq_progressive_state = {
        "enabled": progressive_policy == "importance",
        "entropy": 0.0,
        "entropy_updates": 0,
        "high_uncertainty": False,
        "entropy_threshold": entropy_threshold,
        "adaptive_entropy": adaptive_entropy,
        "entropy_std_alpha": entropy_std_alpha,
        "entropy_min_threshold": entropy_min_threshold,
        "entropy_ema_decay": entropy_ema_decay,
        "entropy_warmup_steps": entropy_warmup_steps,
        "shrink_fraction_low_uncertainty": shrink_fraction_low_uncertainty,
        "shrink_fraction_high_uncertainty": shrink_fraction_high_uncertainty,
        "min_shrink_tokens": min_shrink_tokens,
        "max_shrink_tokens": max_shrink_tokens,
        "single_step_shrink_cooldown": single_step_shrink_cooldown,
        "importance_block_size": importance_block_size,
        "anchor_keep_ratio": anchor_keep_ratio,
        "anchor_min_k_bits": anchor_min_k_bits,
        "anchor_min_v_bits": anchor_min_v_bits,
        "budget_scale": budget_scale,
        "protection_budget_threshold": protection_budget_threshold,
        "low_budget_protected_generated_tokens": low_budget_protected_generated_tokens,
        "high_budget_protected_generated_tokens": high_budget_protected_generated_tokens,
        "resolved_protected_generated_tokens": n_protected_generated_tokens,
        "generated_protection_mode": generated_protection_mode,
        "generated_protection_scope": generated_protection_scope,
        "generated_protection_keep_ratio": generated_protection_keep_ratio,
        "generated_protection_prefix_blocks": generated_protection_prefix_blocks,
        "generated_protection_min_blocks": generated_protection_min_blocks,
        "generated_protection_max_blocks": generated_protection_max_blocks,
        "generated_protection_min_k_bits": generated_protection_min_k_bits,
        "generated_protection_min_v_bits": generated_protection_min_v_bits,
    }
    reset_entropy_state(model.pm_kvq_progressive_state)
    model.pm_kvq_entropy_processor = PMKVQEntropyLogitsProcessor(model.pm_kvq_progressive_state)
    if progressive_policy == "importance":
        wrap_model_forward_for_entropy(model)

    for layer_idx, (layer, kv_budget) in enumerate(zip(layers, kv_budgets)):
        attn = layer.self_attn
        attn.layer_idx = layer_idx
        attn.forward = MethodType(PROGRESSIVE_ATTENTION_FORWARD[model_type], attn)
        attn.n_sink_token = n_sink_token
        attn.n_sink_token_bits = n_sink_token_bits
        attn.n_window_token = n_window_token
        attn.n_window_token_bits = n_window_token_bits
        attn.n_init_kv_bits = n_init_kv_bits
        attn.kv_budget = float(kv_budget)
        attn.progressive_policy = progressive_policy
        attn.revisit_weight = revisit_weight
        attn.revisit_threshold = revisit_threshold
        attn.attention_ema_decay = attention_ema_decay
        attn.progressive_state = model.pm_kvq_progressive_state
        attn.min_k_bits = min_k_bits
        attn.min_v_bits = min_v_bits
        attn.max_kv_bit_gap = max_kv_bit_gap
        attn.max_shrink_tokens = max_shrink_tokens
        attn.single_step_shrink_cooldown = single_step_shrink_cooldown
        attn.importance_block_size = importance_block_size
        attn.anchor_keep_ratio = anchor_keep_ratio
        attn.anchor_min_k_bits = anchor_min_k_bits
        attn.anchor_min_v_bits = anchor_min_v_bits
        attn.n_protected_prompt_tokens = n_protected_prompt_tokens
        attn.n_protected_generated_tokens = n_protected_generated_tokens
        attn.generated_protection_mode = generated_protection_mode
        attn.generated_protection_scope = generated_protection_scope
        attn.generated_protection_keep_ratio = generated_protection_keep_ratio
        attn.generated_protection_prefix_blocks = generated_protection_prefix_blocks
        attn.generated_protection_min_blocks = generated_protection_min_blocks
        attn.generated_protection_max_blocks = generated_protection_max_blocks
        attn.generated_protection_min_k_bits = generated_protection_min_k_bits
        attn.generated_protection_min_v_bits = generated_protection_min_v_bits
        attn.budget_tolerance_mb = budget_tolerance_mb
        attn.pmkvq_track_stats = pmkvq_track_stats
        attn.logical_kv_peak_mb = 0.0
        attn.logical_kv_last_mb = 0.0
        attn.k_bits = None
        attn.v_bits = None
        attn.n_bits = None
        attn.attention_mass = None
        attn.revisit_count = None
        attn.importance_score = None
        attn.anchor_mask = None
        attn.generated_protection_mask = None
        attn.k_last_shrink_step = None
        attn.v_last_shrink_step = None
        attn.anchor_token_count = 0
        attn.anchor_block_count = 0
        attn.generated_protection_token_count = 0
        attn.generated_protection_block_count = 0
        attn.generated_protection_prefix_token_count = 0
        attn.generated_protection_prefix_block_count = 0
        attn.generated_protection_history_token_count = 0
        attn.generated_protection_history_block_count = 0
        attn.generated_protection_candidate_token_count = 0
        attn.pmkvq_prompt_len = 0
        attn.n_protected_prefix_in_memory = 0


def _normalize_kv_budgets(kv_budgets, n_layers):
    if isinstance(kv_budgets, str):
        kv_budgets = torch.load(kv_budgets)

    if isinstance(kv_budgets, torch.Tensor):
        kv_budgets = kv_budgets.detach().cpu().tolist()

    if isinstance(kv_budgets, (int, float)):
        return [float(kv_budgets)] * n_layers

    if kv_budgets is None:
        raise ValueError("kv_budgets is required for PM-KVQ progressive quantization.")

    if len(kv_budgets) != n_layers:
        raise ValueError(f"Expected {n_layers} layer budgets, got {len(kv_budgets)}.")

    return [float(budget) for budget in kv_budgets]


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
