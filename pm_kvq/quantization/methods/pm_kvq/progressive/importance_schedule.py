import torch
import math
from transformers.generation.logits_process import LogitsProcessor

from pm_kvq.quantization.quantizer.quantizer import UntrainableQuantizer


QUANTIZERS = {
    16: UntrainableQuantizer(n_bits=16, granularity="per_group", symmetric=False, group_size=128, round_zeros=False),
    8: UntrainableQuantizer(n_bits=8, granularity="per_group", symmetric=False, group_size=128, round_zeros=False),
    4: UntrainableQuantizer(n_bits=4, granularity="per_group", symmetric=False, group_size=128, round_zeros=False),
    2: UntrainableQuantizer(n_bits=2, granularity="per_group", symmetric=False, group_size=128, round_zeros=False),
    1: UntrainableQuantizer(n_bits=1, granularity="per_group", symmetric=False, group_size=128, round_zeros=False),
}


class PMKVQEntropyLogitsProcessor(LogitsProcessor):
    def __init__(self, progressive_state):
        self.progressive_state = progressive_state

    def __call__(self, input_ids, scores):
        update_entropy_state(self.progressive_state, scores, source="logits_processor")
        return scores


def reset_entropy_state(progressive_state):
    progressive_state["entropy"] = 0.0
    progressive_state["entropy_updates"] = 0
    progressive_state["entropy_forward_updates"] = 0
    progressive_state["entropy_processor_updates"] = 0
    progressive_state["high_uncertainty_updates"] = 0
    progressive_state["entropy_min"] = None
    progressive_state["entropy_max"] = None
    progressive_state["entropy_sum"] = 0.0
    progressive_state["entropy_mean"] = 0.0
    progressive_state["entropy_ema_updates"] = 0
    progressive_state["entropy_ema_mean"] = None
    progressive_state["entropy_ema_sq"] = None
    progressive_state["entropy_ema_std"] = 0.0
    progressive_state["entropy_threshold_effective"] = progressive_state.get("entropy_threshold", 3.0)
    progressive_state["high_uncertainty"] = False
    progressive_state["anchor_floor_relaxations"] = 0
    progressive_state["shrink_cooldown_relaxations"] = 0


def update_entropy_state(progressive_state, scores, source="forward"):
    if not progressive_state or not progressive_state.get("enabled", False) or scores is None:
        return

    if not torch.is_tensor(scores):
        return

    if scores.ndim >= 3:
        scores = scores[:, -1, :]
    if scores.ndim < 2:
        return

    with torch.no_grad():
        probs = torch.softmax(scores.float(), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean()
        entropy_value = float(entropy.detach().cpu())

    effective_threshold = _get_effective_entropy_threshold(progressive_state, entropy_value)
    progressive_state["entropy"] = entropy_value
    progressive_state["entropy_threshold_effective"] = effective_threshold
    is_high_uncertainty = entropy_value >= effective_threshold
    progressive_state["high_uncertainty"] = is_high_uncertainty
    if is_high_uncertainty:
        progressive_state["high_uncertainty_updates"] = progressive_state.get("high_uncertainty_updates", 0) + 1
    progressive_state["entropy_updates"] = progressive_state.get("entropy_updates", 0) + 1
    if source == "forward":
        progressive_state["entropy_forward_updates"] = progressive_state.get("entropy_forward_updates", 0) + 1
    elif source == "logits_processor":
        progressive_state["entropy_processor_updates"] = progressive_state.get("entropy_processor_updates", 0) + 1

    prev_min = progressive_state.get("entropy_min", None)
    prev_max = progressive_state.get("entropy_max", None)
    progressive_state["entropy_min"] = entropy_value if prev_min is None else min(prev_min, entropy_value)
    progressive_state["entropy_max"] = entropy_value if prev_max is None else max(prev_max, entropy_value)
    progressive_state["entropy_sum"] = progressive_state.get("entropy_sum", 0.0) + entropy_value
    progressive_state["entropy_mean"] = progressive_state["entropy_sum"] / max(progressive_state["entropy_updates"], 1)
    _update_entropy_ema(progressive_state, entropy_value)


def _get_effective_entropy_threshold(progressive_state, entropy_value):
    if not progressive_state.get("adaptive_entropy", False):
        return float(progressive_state.get("entropy_threshold", 3.0))

    ema_updates = int(progressive_state.get("entropy_ema_updates", 0))
    warmup_steps = int(progressive_state.get("entropy_warmup_steps", 16))
    ema_mean = progressive_state.get("entropy_ema_mean", None)
    ema_sq = progressive_state.get("entropy_ema_sq", None)
    if ema_updates < warmup_steps or ema_mean is None or ema_sq is None:
        return float(progressive_state.get("entropy_threshold", 3.0))

    variance = max(float(ema_sq) - float(ema_mean) * float(ema_mean), 0.0)
    entropy_std = math.sqrt(variance)
    entropy_std = max(entropy_std, float(progressive_state.get("entropy_std_floor", 1e-4)))
    alpha = float(progressive_state.get("entropy_std_alpha", 1.5))
    adaptive_threshold = float(ema_mean) + alpha * entropy_std
    min_threshold = float(progressive_state.get("entropy_min_threshold", 0.5))
    return max(adaptive_threshold, min_threshold)


def _update_entropy_ema(progressive_state, entropy_value):
    decay = float(progressive_state.get("entropy_ema_decay", 0.95))
    decay = min(max(decay, 0.0), 0.9999)
    ema_mean = progressive_state.get("entropy_ema_mean", None)
    ema_sq = progressive_state.get("entropy_ema_sq", None)
    value_sq = entropy_value * entropy_value

    if ema_mean is None or ema_sq is None:
        ema_mean = entropy_value
        ema_sq = value_sq
    else:
        ema_mean = decay * float(ema_mean) + (1.0 - decay) * entropy_value
        ema_sq = decay * float(ema_sq) + (1.0 - decay) * value_sq

    variance = max(float(ema_sq) - float(ema_mean) * float(ema_mean), 0.0)
    progressive_state["entropy_ema_updates"] = progressive_state.get("entropy_ema_updates", 0) + 1
    progressive_state["entropy_ema_mean"] = float(ema_mean)
    progressive_state["entropy_ema_sq"] = float(ema_sq)
    progressive_state["entropy_ema_std"] = math.sqrt(variance)


def wrap_model_forward_for_entropy(model):
    if getattr(model, "pm_kvq_entropy_forward_wrapped", False):
        return

    original_forward = model.forward

    def pm_kvq_forward_with_entropy(*args, **kwargs):
        outputs = original_forward(*args, **kwargs)
        state = getattr(model, "pm_kvq_progressive_state", None)
        if state is not None and state.get("enabled", False):
            logits = None
            if hasattr(outputs, "logits"):
                logits = outputs.logits
            elif isinstance(outputs, (tuple, list)) and outputs:
                logits = outputs[0]
            update_entropy_state(state, logits, source="forward")
        return outputs

    model.pm_kvq_original_forward = original_forward
    model.forward = pm_kvq_forward_with_entropy
    model.pm_kvq_entropy_forward_wrapped = True


def get_cache_seq_length(past_key_value, layer_idx):
    if hasattr(past_key_value, "get_seq_length"):
        try:
            seq_len = past_key_value.get_seq_length(layer_idx)
        except TypeError:
            seq_len = past_key_value.get_seq_length()
        if seq_len:
            return seq_len

    if hasattr(past_key_value, "key_cache") and len(past_key_value.key_cache) > layer_idx:
        return past_key_value.key_cache[layer_idx].shape[-2]

    return 0


def force_attention_weights(self, kwargs):
    if getattr(self, "progressive_policy", "time") == "importance":
        kwargs["output_attentions"] = True
    return kwargs


def prepare_progressive_state(self, current_key_value_len, update_key_value_len, device):
    n_init_bits = int(getattr(self, "n_init_kv_bits", 16))
    past_key_value_len = max(current_key_value_len - update_key_value_len, 0)

    if past_key_value_len == 0 or getattr(self, "k_bits", None) is None or getattr(self, "v_bits", None) is None:
        self.pmkvq_prompt_len = current_key_value_len if update_key_value_len > 1 else 0
        self.k_bits = torch.full((current_key_value_len,), n_init_bits, dtype=torch.int32, device=device)
        self.v_bits = torch.full((current_key_value_len,), n_init_bits, dtype=torch.int32, device=device)
        self.attention_mass = torch.zeros(current_key_value_len, dtype=torch.float32, device=device)
        self.revisit_count = torch.zeros(current_key_value_len, dtype=torch.float32, device=device)
        self.importance_score = torch.zeros(current_key_value_len, dtype=torch.float32, device=device)
        self.anchor_mask = torch.zeros(current_key_value_len, dtype=torch.bool, device=device)
        self.k_last_shrink_step = torch.full((current_key_value_len,), -1, dtype=torch.int32, device=device)
        self.v_last_shrink_step = torch.full((current_key_value_len,), -1, dtype=torch.int32, device=device)
    else:
        self.k_bits = _resize_buffer(self.k_bits, current_key_value_len, device, torch.int32, n_init_bits)
        self.v_bits = _resize_buffer(self.v_bits, current_key_value_len, device, torch.int32, n_init_bits)
        self.attention_mass = _resize_buffer(self.attention_mass, current_key_value_len, device, torch.float32, 0.0)
        self.revisit_count = _resize_buffer(self.revisit_count, current_key_value_len, device, torch.float32, 0.0)
        self.importance_score = _resize_buffer(self.importance_score, current_key_value_len, device, torch.float32, 0.0)
        self.anchor_mask = _resize_buffer(self.anchor_mask, current_key_value_len, device, torch.bool, False)
        self.k_last_shrink_step = _resize_buffer(self.k_last_shrink_step, current_key_value_len, device, torch.int32, -1)
        self.v_last_shrink_step = _resize_buffer(self.v_last_shrink_step, current_key_value_len, device, torch.int32, -1)

    self.n_bits = torch.minimum(self.k_bits, self.v_bits)
    self.n_sink_token_in_memory = min(int(getattr(self, "n_sink_token", 0)), current_key_value_len)
    available_for_window = max(current_key_value_len - self.n_sink_token_in_memory, 0)
    self.n_window_token_in_memory = min(int(getattr(self, "n_window_token", 0)), available_for_window)
    self.n_protected_prefix_in_memory = _protected_prefix_len(self, current_key_value_len)
    self.anchor_token_count = int(getattr(self, "anchor_mask", torch.zeros(0, device=device)).sum().item())
    self.anchor_block_count = int(getattr(self, "anchor_block_count", 0))
    self.generated_protection_token_count = int(getattr(self, "generated_protection_token_count", 0))
    self.generated_protection_block_count = int(getattr(self, "generated_protection_block_count", 0))
    self.generated_protection_prefix_token_count = int(getattr(self, "generated_protection_prefix_token_count", 0))
    self.generated_protection_prefix_block_count = int(getattr(self, "generated_protection_prefix_block_count", 0))
    self.generated_protection_history_token_count = int(getattr(self, "generated_protection_history_token_count", 0))
    self.generated_protection_history_block_count = int(getattr(self, "generated_protection_history_block_count", 0))
    self.generated_protection_candidate_token_count = int(
        getattr(self, "generated_protection_candidate_token_count", 0)
    )


def update_importance_stats(self, attn_weights, current_key_value_len, update_key_value_len):
    if attn_weights is None or current_key_value_len <= 0:
        return

    kv_len = min(current_key_value_len, attn_weights.shape[-1], self.importance_score.numel())
    if kv_len <= 0:
        return

    n_recent_queries = max(1, min(update_key_value_len, attn_weights.shape[-2]))
    attention = attn_weights[..., -n_recent_queries:, :kv_len].detach().float().mean(dim=-2)
    reduce_dims = tuple(range(attention.ndim - 1))
    if reduce_dims:
        attention = attention.mean(dim=reduce_dims)
    attention = attention.to(device=self.importance_score.device, dtype=torch.float32)

    attention_mass = self.attention_mass[:kv_len]
    attention_mass.mul_(self.attention_ema_decay).add_(attention, alpha=1 - self.attention_ema_decay)

    threshold = max(float(getattr(self, "revisit_threshold", 0.01)), 1.0 / max(float(kv_len), 1.0))
    revisit_count = self.revisit_count[:kv_len]
    revisit_count.add_((attention >= threshold).to(revisit_count.dtype))

    normalized_revisit = revisit_count / revisit_count.max().clamp_min(1.0)
    token_score = attention_mass + self.revisit_weight * normalized_revisit
    self.importance_score[:kv_len] = _expand_block_importance(self, token_score, kv_len)


def estimate_kv_memory_mb(self, current_key_value_len):
    k_dim = self.k_proj.out_features
    v_dim = self.v_proj.out_features
    k_bits = self.k_bits[:current_key_value_len].clamp_min(0).float().sum().item()
    v_bits = self.v_bits[:current_key_value_len].clamp_min(0).float().sum().item()
    return (k_dim * k_bits + v_dim * v_bits) / (8 * 1024 * 1024)


def apply_importance_aware_shrink(self, past_key_value, current_key_value_len):
    eligible_start = _protected_prefix_len(self, current_key_value_len)
    eligible_end = current_key_value_len - self.n_window_token_in_memory
    if eligible_end <= eligible_start:
        _raise_budget_error(self, current_key_value_len)

    state = getattr(self, "progressive_state", None) or {}
    while _is_over_layer_budget(self, current_key_value_len):
        high_uncertainty = bool(state.get("high_uncertainty", False))
        did_shrink = _shrink_axis(self, past_key_value, current_key_value_len, eligible_start, eligible_end, axis="v")
        if not _is_over_layer_budget(self, current_key_value_len):
            break

        has_v_room = torch.any(self.v_bits[eligible_start:eligible_end] > self.min_v_bits).item()
        if (not high_uncertainty) or (not has_v_room) or (not did_shrink):
            did_shrink = _shrink_axis(self, past_key_value, current_key_value_len, eligible_start, eligible_end, axis="k") or did_shrink

        if not did_shrink and bool(state.get("single_step_shrink_cooldown", True)):
            state["shrink_cooldown_relaxations"] = state.get("shrink_cooldown_relaxations", 0) + 1
            did_shrink = _shrink_axis(
                self,
                past_key_value,
                current_key_value_len,
                eligible_start,
                eligible_end,
                axis="v",
                ignore_step_cooldown=True,
            ) or did_shrink
            if _is_over_layer_budget(self, current_key_value_len):
                did_shrink = _shrink_axis(
                    self,
                    past_key_value,
                    current_key_value_len,
                    eligible_start,
                    eligible_end,
                    axis="k",
                    ignore_step_cooldown=True,
                ) or did_shrink

        if not did_shrink and float(getattr(self, "anchor_keep_ratio", 0.0)) > 0:
            state["anchor_floor_relaxations"] = state.get("anchor_floor_relaxations", 0) + 1
            did_shrink = _shrink_axis(
                self,
                past_key_value,
                current_key_value_len,
                eligible_start,
                eligible_end,
                axis="v",
                ignore_anchor_floor=True,
            ) or did_shrink
            if _is_over_layer_budget(self, current_key_value_len):
                did_shrink = _shrink_axis(
                    self,
                    past_key_value,
                    current_key_value_len,
                    eligible_start,
                    eligible_end,
                    axis="k",
                    ignore_anchor_floor=True,
                ) or did_shrink

        if not did_shrink:
            _raise_budget_error(self, current_key_value_len)

    self.n_bits = torch.minimum(self.k_bits, self.v_bits)


def apply_time_aware_shrink(self, past_key_value, current_key_value_len):
    eligible_start = _protected_prefix_len(self, current_key_value_len)
    eligible_end = current_key_value_len - self.n_window_token_in_memory
    if eligible_end <= eligible_start:
        _raise_budget_error(self, current_key_value_len)

    while _is_over_layer_budget(self, current_key_value_len):
        did_shrink = False
        did_shrink = _shrink_axis_one_step(self, past_key_value, eligible_start, eligible_end, axis="k") or did_shrink
        did_shrink = _shrink_axis_one_step(self, past_key_value, eligible_start, eligible_end, axis="v") or did_shrink
        if not did_shrink:
            _raise_budget_error(self, current_key_value_len)

    self.n_bits = torch.minimum(self.k_bits, self.v_bits)


def record_layer_stats(self, current_key_value_len):
    if not getattr(self, "pmkvq_track_stats", False):
        return

    current_mb = estimate_kv_memory_mb(self, current_key_value_len)
    self.logical_kv_last_mb = current_mb
    self.logical_kv_peak_mb = max(float(getattr(self, "logical_kv_peak_mb", 0.0)), current_mb)

    state = getattr(self, "progressive_state", None)
    if state is None:
        return

    layer_stats = state.setdefault("layer_stats", {})
    layer_stats[str(self.layer_idx)] = {
        "budget_mb": float(self.kv_budget),
        "budget_tolerance_mb": float(getattr(self, "budget_tolerance_mb", 0.0)),
        "logical_kv_last_mb": float(self.logical_kv_last_mb),
        "logical_kv_peak_mb": float(self.logical_kv_peak_mb),
        "seq_len": int(current_key_value_len),
        "prompt_len": int(getattr(self, "pmkvq_prompt_len", 0)),
        "protected_prefix_len": int(getattr(self, "n_protected_prefix_in_memory", 0)),
        "importance_block_size": int(getattr(self, "importance_block_size", 1)),
        "anchor_keep_ratio": float(getattr(self, "anchor_keep_ratio", 0.0)),
        "anchor_token_count": int(getattr(self, "anchor_token_count", 0)),
        "anchor_block_count": int(getattr(self, "anchor_block_count", 0)),
        "generated_protection_mode": str(getattr(self, "generated_protection_mode", "hard")),
        "generated_protection_scope": str(getattr(self, "generated_protection_scope", "prefix")),
        "generated_protection_keep_ratio": float(getattr(self, "generated_protection_keep_ratio", 0.0)),
        "generated_protection_prefix_blocks": int(getattr(self, "generated_protection_prefix_blocks", 2)),
        "generated_protection_min_blocks": int(getattr(self, "generated_protection_min_blocks", 1)),
        "generated_protection_max_blocks": int(getattr(self, "generated_protection_max_blocks", 0)),
        "generated_protection_token_count": int(getattr(self, "generated_protection_token_count", 0)),
        "generated_protection_block_count": int(getattr(self, "generated_protection_block_count", 0)),
        "generated_protection_prefix_token_count": int(
            getattr(self, "generated_protection_prefix_token_count", 0)
        ),
        "generated_protection_prefix_block_count": int(
            getattr(self, "generated_protection_prefix_block_count", 0)
        ),
        "generated_protection_history_token_count": int(
            getattr(self, "generated_protection_history_token_count", 0)
        ),
        "generated_protection_history_block_count": int(
            getattr(self, "generated_protection_history_block_count", 0)
        ),
        "generated_protection_candidate_token_count": int(
            getattr(self, "generated_protection_candidate_token_count", 0)
        ),
    }


def collect_pmkvq_model_stats(model):
    from pm_kvq.utils.modeling_utils import get_llm_layers

    layers = get_llm_layers(model)
    summary = {
        "total_logical_kv_last_mb": 0.0,
        "total_logical_kv_peak_mb": 0.0,
        "total_budget_mb": 0.0,
        "layers": [],
        "progressive_state": getattr(model, "pm_kvq_progressive_state", {}),
    }

    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        if getattr(attn, "k_bits", None) is None or getattr(attn, "v_bits", None) is None:
            continue

        seq_len = int(attn.k_bits.numel())
        logical_last_mb = estimate_kv_memory_mb(attn, seq_len)
        logical_peak_mb = max(float(getattr(attn, "logical_kv_peak_mb", 0.0)), logical_last_mb)
        budget_mb = float(getattr(attn, "kv_budget", 0.0))

        layer_summary = {
            "layer_idx": layer_idx,
            "seq_len": seq_len,
            "prompt_len": int(getattr(attn, "pmkvq_prompt_len", 0)),
            "protected_prefix_len": int(getattr(attn, "n_protected_prefix_in_memory", 0)),
            "budget_mb": budget_mb,
            "budget_tolerance_mb": float(getattr(attn, "budget_tolerance_mb", 0.0)),
            "logical_kv_last_mb": logical_last_mb,
            "logical_kv_peak_mb": logical_peak_mb,
            "importance_block_size": int(getattr(attn, "importance_block_size", 1)),
            "anchor_keep_ratio": float(getattr(attn, "anchor_keep_ratio", 0.0)),
            "anchor_token_count": int(getattr(attn, "anchor_token_count", 0)),
            "anchor_block_count": int(getattr(attn, "anchor_block_count", 0)),
            "generated_protection_mode": str(getattr(attn, "generated_protection_mode", "hard")),
            "generated_protection_scope": str(getattr(attn, "generated_protection_scope", "prefix")),
            "generated_protection_keep_ratio": float(getattr(attn, "generated_protection_keep_ratio", 0.0)),
            "generated_protection_prefix_blocks": int(getattr(attn, "generated_protection_prefix_blocks", 2)),
            "generated_protection_min_blocks": int(getattr(attn, "generated_protection_min_blocks", 1)),
            "generated_protection_max_blocks": int(getattr(attn, "generated_protection_max_blocks", 0)),
            "generated_protection_token_count": int(getattr(attn, "generated_protection_token_count", 0)),
            "generated_protection_block_count": int(getattr(attn, "generated_protection_block_count", 0)),
            "generated_protection_prefix_token_count": int(
                getattr(attn, "generated_protection_prefix_token_count", 0)
            ),
            "generated_protection_prefix_block_count": int(
                getattr(attn, "generated_protection_prefix_block_count", 0)
            ),
            "generated_protection_history_token_count": int(
                getattr(attn, "generated_protection_history_token_count", 0)
            ),
            "generated_protection_history_block_count": int(
                getattr(attn, "generated_protection_history_block_count", 0)
            ),
            "generated_protection_candidate_token_count": int(
                getattr(attn, "generated_protection_candidate_token_count", 0)
            ),
            "k_bits": _bit_histogram(attn.k_bits),
            "v_bits": _bit_histogram(attn.v_bits),
        }
        summary["layers"].append(layer_summary)
        summary["total_logical_kv_last_mb"] += logical_last_mb
        summary["total_logical_kv_peak_mb"] += logical_peak_mb
        summary["total_budget_mb"] += budget_mb

    return summary


def _resize_buffer(buffer, length, device, dtype, fill_value):
    if buffer is None:
        return torch.full((length,), fill_value, dtype=dtype, device=device)

    buffer = buffer.to(device=device, dtype=dtype)
    if buffer.numel() == length:
        return buffer

    resized = torch.full((length,), fill_value, dtype=dtype, device=device)
    n_copy = min(buffer.numel(), length)
    if n_copy > 0:
        resized[:n_copy] = buffer[:n_copy]
    return resized


def _expand_block_importance(self, token_score, kv_len):
    block_size = max(int(getattr(self, "importance_block_size", 1)), 1)
    if block_size <= 1 or kv_len <= 0:
        return token_score

    n_blocks = int(math.ceil(float(kv_len) / float(block_size)))
    padded_len = n_blocks * block_size
    padded = torch.full((padded_len,), -float("inf"), dtype=token_score.dtype, device=token_score.device)
    padded[:kv_len] = token_score
    block_scores = padded.view(n_blocks, block_size).max(dim=1).values
    return block_scores.repeat_interleave(block_size)[:kv_len]


def _protected_prefix_len(self, current_key_value_len):
    sink_tokens = int(getattr(self, "n_sink_token_in_memory", 0))
    if getattr(self, "progressive_policy", "time") != "importance":
        return min(max(sink_tokens, 0), current_key_value_len)

    prompt_len = int(getattr(self, "pmkvq_prompt_len", 0))
    prompt_limit = int(getattr(self, "n_protected_prompt_tokens", 0))
    generated_limit = max(int(getattr(self, "n_protected_generated_tokens", 0)), 0)

    if prompt_limit < 0:
        protected_prompt = prompt_len
    else:
        protected_prompt = min(prompt_len, max(prompt_limit, 0))

    min_prefix = max(sink_tokens, protected_prompt)
    if _generated_protection_mode(self) == "hard":
        requested_prefix = max(min_prefix, protected_prompt + generated_limit)
    else:
        requested_prefix = min_prefix
    requested_prefix = min(max(requested_prefix, 0), current_key_value_len)
    return _cap_protected_prefix_to_budget(self, current_key_value_len, requested_prefix, min_prefix)


def _cap_protected_prefix_to_budget(self, current_key_value_len, requested_prefix, min_prefix):
    window_tokens = int(getattr(self, "n_window_token_in_memory", 0))
    window_tokens = min(max(window_tokens, 0), max(current_key_value_len - requested_prefix, 0))
    middle_tokens = max(current_key_value_len - requested_prefix - window_tokens, 0)

    min_k_bits = int(getattr(self, "min_k_bits", 4))
    min_v_bits = int(getattr(self, "min_v_bits", 4))
    k_dim = self.k_proj.out_features
    v_dim = self.v_proj.out_features

    k_bits_sum = 16 * (requested_prefix + window_tokens) + min_k_bits * middle_tokens
    v_bits_sum = 16 * (requested_prefix + window_tokens) + min_v_bits * middle_tokens
    min_memory_mb = (k_dim * k_bits_sum + v_dim * v_bits_sum) / (8 * 1024 * 1024)
    over_budget_mb = min_memory_mb - float(getattr(self, "kv_budget", 0.0))
    if over_budget_mb <= 0 or requested_prefix <= min_prefix:
        return min(max(requested_prefix, 0), current_key_value_len)

    saving_per_token_mb = (
        k_dim * (16 - min_k_bits) + v_dim * (16 - min_v_bits)
    ) / (8 * 1024 * 1024)
    if saving_per_token_mb <= 0:
        return min(max(requested_prefix, 0), current_key_value_len)

    n_reduce = int(math.ceil(over_budget_mb / saving_per_token_mb))
    capped_prefix = max(min_prefix, requested_prefix - n_reduce)
    return min(max(capped_prefix, 0), current_key_value_len)


def _effective_min_bits(self, current_key_value_len, eligible_start, eligible_end, axis, ignore_anchor_floor=False):
    base_min_bits = int(getattr(self, "min_v_bits", 4) if axis == "v" else getattr(self, "min_k_bits", 4))
    effective_min = torch.full(
        (current_key_value_len,),
        base_min_bits,
        dtype=torch.int32,
        device=self.k_bits.device,
    )
    if ignore_anchor_floor or getattr(self, "progressive_policy", "time") != "importance":
        return effective_min

    anchor_mask = _refresh_anchor_mask(self, current_key_value_len, eligible_start, eligible_end)
    if torch.any(anchor_mask):
        anchor_min_bits = int(
            getattr(self, "anchor_min_v_bits", 8) if axis == "v" else getattr(self, "anchor_min_k_bits", 8)
        )
        anchor_min_bits = max(anchor_min_bits, base_min_bits)
        anchor_floor = torch.full_like(effective_min, anchor_min_bits)
        effective_min = torch.where(anchor_mask, anchor_floor, effective_min)

    generated_mask = _refresh_generated_protection_mask(self, current_key_value_len, eligible_start, eligible_end)
    if torch.any(generated_mask):
        generated_min_bits = int(
            getattr(self, "generated_protection_min_v_bits", 8)
            if axis == "v"
            else getattr(self, "generated_protection_min_k_bits", 8)
        )
        generated_min_bits = max(generated_min_bits, base_min_bits)
        generated_floor = torch.full_like(effective_min, generated_min_bits)
        effective_min = torch.where(generated_mask, generated_floor, effective_min)

    return effective_min


def _refresh_anchor_mask(self, current_key_value_len, eligible_start, eligible_end):
    mask = torch.zeros(current_key_value_len, dtype=torch.bool, device=self.importance_score.device)
    keep_ratio = float(getattr(self, "anchor_keep_ratio", 0.0))
    if keep_ratio <= 0.0 or eligible_end <= eligible_start or current_key_value_len <= 0:
        self.anchor_mask = mask
        self.anchor_token_count = 0
        self.anchor_block_count = 0
        return mask

    block_size = max(int(getattr(self, "importance_block_size", 1)), 1)
    n_blocks = int(math.ceil(float(current_key_value_len) / float(block_size)))
    padded_len = n_blocks * block_size
    padded = torch.full(
        (padded_len,),
        -float("inf"),
        dtype=self.importance_score.dtype,
        device=self.importance_score.device,
    )
    padded[:current_key_value_len] = self.importance_score[:current_key_value_len]
    block_scores = padded.view(n_blocks, block_size).max(dim=1).values

    first_block = int(eligible_start // block_size)
    last_block = int((eligible_end - 1) // block_size)
    eligible_block_scores = block_scores[first_block : last_block + 1]
    positive_mask = eligible_block_scores > 0
    positive_count = int(positive_mask.sum().item())
    if positive_count <= 0:
        self.anchor_mask = mask
        self.anchor_token_count = 0
        self.anchor_block_count = 0
        return mask

    n_anchor_blocks = max(1, int(math.ceil(float(positive_count) * keep_ratio)))
    n_anchor_blocks = min(n_anchor_blocks, positive_count)
    positive_scores = eligible_block_scores[positive_mask]
    positive_positions = torch.arange(first_block, last_block + 1, device=self.importance_score.device)[positive_mask]
    top_positions = positive_positions[torch.topk(positive_scores, n_anchor_blocks).indices]

    for block_idx in top_positions.detach().cpu().tolist():
        start = max(int(block_idx) * block_size, eligible_start)
        end = min((int(block_idx) + 1) * block_size, eligible_end, current_key_value_len)
        if end > start:
            mask[start:end] = True

    self.anchor_mask = mask
    self.anchor_token_count = int(mask.sum().item())
    self.anchor_block_count = int(n_anchor_blocks)
    return mask


def _refresh_generated_protection_mask(self, current_key_value_len, eligible_start, eligible_end):
    mask = torch.zeros(current_key_value_len, dtype=torch.bool, device=self.importance_score.device)
    mode = _generated_protection_mode(self)
    scope = _generated_protection_scope(self)
    keep_ratio = float(getattr(self, "generated_protection_keep_ratio", 0.25))
    generated_limit = max(int(getattr(self, "n_protected_generated_tokens", 0)), 0)
    if mode != "soft" or keep_ratio <= 0.0 or generated_limit <= 0 or eligible_end <= eligible_start:
        _reset_generated_protection_stats(self, mask)
        return mask

    prompt_len = int(getattr(self, "pmkvq_prompt_len", 0))
    history_start = max(prompt_len, eligible_start)
    history_end = min(eligible_end, current_key_value_len)
    prefix_start = history_start
    prefix_end = min(prompt_len + generated_limit, history_end, current_key_value_len)

    candidate_start = history_start if scope in ("history", "hybrid") else prefix_start
    candidate_end = history_end if scope in ("history", "hybrid") else prefix_end
    if candidate_end <= candidate_start:
        _reset_generated_protection_stats(self, mask)
        return mask

    block_size = max(int(getattr(self, "importance_block_size", 1)), 1)
    block_scores = _range_block_scores(self, current_key_value_len, block_size, candidate_start, candidate_end)

    first_block = int(candidate_start // block_size)
    last_block = int((candidate_end - 1) // block_size)
    positive_count = _count_positive_blocks(block_scores, first_block, last_block)
    if positive_count <= 0:
        _reset_generated_protection_stats(self, mask)
        self.generated_protection_candidate_token_count = int(candidate_end - candidate_start)
        return mask

    n_keep_blocks = max(_generated_protection_min_blocks(self), int(math.ceil(float(positive_count) * keep_ratio)))
    max_blocks = _generated_protection_max_blocks(self, generated_limit, block_size)
    if max_blocks > 0:
        n_keep_blocks = min(n_keep_blocks, max_blocks)
    n_keep_blocks = min(n_keep_blocks, positive_count)

    if scope == "hybrid":
        prefix_blocks = min(_generated_protection_prefix_blocks(self), n_keep_blocks)
        prefix_block_scores = _range_block_scores(self, current_key_value_len, block_size, prefix_start, prefix_end)
        prefix_top = _select_top_blocks(
            prefix_block_scores,
            int(prefix_start // block_size),
            int((prefix_end - 1) // block_size) if prefix_end > prefix_start else -1,
            prefix_blocks,
        )
        remaining = n_keep_blocks - len(prefix_top)
        tail_start = prefix_end
        history_block_scores = _range_block_scores(self, current_key_value_len, block_size, tail_start, history_end)
        history_top = _select_top_blocks(
            history_block_scores,
            int(tail_start // block_size) if history_end > tail_start else 0,
            int((history_end - 1) // block_size) if history_end > tail_start else -1,
            remaining,
        )
        top_positions = prefix_top + history_top
        prefix_token_count = _mark_selected_blocks(mask, prefix_top, block_size, prefix_start, prefix_end, current_key_value_len)
        history_token_count = _mark_selected_blocks(
            mask,
            history_top,
            block_size,
            tail_start,
            history_end,
            current_key_value_len,
        )
    else:
        top_positions = _select_top_blocks(block_scores, first_block, last_block, n_keep_blocks)
        token_count = _mark_selected_blocks(mask, top_positions, block_size, candidate_start, candidate_end, current_key_value_len)
        if scope == "prefix":
            prefix_token_count = token_count
            history_token_count = 0
        else:
            prefix_token_count = 0
            history_token_count = token_count

    self.generated_protection_mask = mask
    self.generated_protection_token_count = int(mask.sum().item())
    self.generated_protection_block_count = int(len(top_positions))
    self.generated_protection_prefix_token_count = int(prefix_token_count)
    self.generated_protection_prefix_block_count = int(len(prefix_top) if scope == "hybrid" else (len(top_positions) if scope == "prefix" else 0))
    self.generated_protection_history_token_count = int(history_token_count)
    self.generated_protection_history_block_count = int(len(history_top) if scope == "hybrid" else (len(top_positions) if scope == "history" else 0))
    self.generated_protection_candidate_token_count = int(candidate_end - candidate_start)
    return mask


def _generated_protection_mode(self):
    mode = str(getattr(self, "generated_protection_mode", "hard")).lower()
    if mode not in ("hard", "soft", "off"):
        return "hard"
    return mode


def _generated_protection_scope(self):
    scope = str(getattr(self, "generated_protection_scope", "prefix")).lower()
    if scope not in ("prefix", "history", "hybrid"):
        return "prefix"
    return scope


def _generated_protection_prefix_blocks(self):
    return max(int(getattr(self, "generated_protection_prefix_blocks", 2)), 0)


def _generated_protection_min_blocks(self):
    return max(int(getattr(self, "generated_protection_min_blocks", 1)), 0)


def _generated_protection_max_blocks(self, generated_limit, block_size):
    explicit_max = int(getattr(self, "generated_protection_max_blocks", 0))
    if explicit_max > 0:
        return explicit_max

    keep_ratio = max(float(getattr(self, "generated_protection_keep_ratio", 0.25)), 0.0)
    if generated_limit <= 0 or block_size <= 0 or keep_ratio <= 0.0:
        return 0

    reference_blocks = int(math.ceil(float(generated_limit) / float(block_size))) + 1
    return max(_generated_protection_min_blocks(self), int(math.ceil(reference_blocks * keep_ratio)))


def _reset_generated_protection_stats(self, mask):
    self.generated_protection_mask = mask
    self.generated_protection_token_count = 0
    self.generated_protection_block_count = 0
    self.generated_protection_prefix_token_count = 0
    self.generated_protection_prefix_block_count = 0
    self.generated_protection_history_token_count = 0
    self.generated_protection_history_block_count = 0
    self.generated_protection_candidate_token_count = 0


def _range_block_scores(self, current_key_value_len, block_size, start, end):
    n_blocks = int(math.ceil(float(current_key_value_len) / float(block_size)))
    padded_len = n_blocks * block_size
    padded = torch.full(
        (padded_len,),
        -float("inf"),
        dtype=self.importance_score.dtype,
        device=self.importance_score.device,
    )
    if end > start:
        padded[start:end] = self.importance_score[start:end]
    return padded.view(n_blocks, block_size).max(dim=1).values


def _mark_selected_blocks(mask, block_indices, block_size, start_bound, end_bound, current_key_value_len):
    token_count = 0
    for block_idx in block_indices:
        start = max(int(block_idx) * block_size, start_bound)
        end = min((int(block_idx) + 1) * block_size, end_bound, current_key_value_len)
        if end <= start:
            continue

        previous = int(mask[start:end].sum().item())
        mask[start:end] = True
        token_count += (end - start) - previous
    return token_count


def _count_positive_blocks(block_scores, first_block, last_block):
    if last_block < first_block:
        return 0
    candidate_scores = block_scores[first_block : last_block + 1]
    return int((candidate_scores > 0).sum().item())


def _select_top_blocks(block_scores, first_block, last_block, n_blocks, excluded_blocks=None):
    if n_blocks <= 0 or last_block < first_block:
        return []

    candidate_scores = block_scores[first_block : last_block + 1]
    positive_mask = candidate_scores > 0
    if excluded_blocks:
        excluded = torch.tensor(
            [int(block_idx) - first_block for block_idx in excluded_blocks],
            dtype=torch.long,
            device=block_scores.device,
        )
        excluded = excluded[(excluded >= 0) & (excluded < positive_mask.numel())]
        if excluded.numel() > 0:
            positive_mask[excluded] = False

    positive_count = int(positive_mask.sum().item())
    if positive_count <= 0:
        return []

    n_blocks = min(int(n_blocks), positive_count)
    positive_scores = candidate_scores[positive_mask]
    positive_positions = torch.arange(first_block, last_block + 1, device=block_scores.device)[positive_mask]
    top_positions = positive_positions[torch.topk(positive_scores, n_blocks).indices]
    return [int(block_idx) for block_idx in top_positions.detach().cpu().tolist()]


def _shrink_axis(
    self,
    past_key_value,
    current_key_value_len,
    eligible_start,
    eligible_end,
    axis,
    ignore_anchor_floor=False,
    ignore_step_cooldown=False,
):
    bits = self.v_bits if axis == "v" else self.k_bits
    last_shrink_step = self.v_last_shrink_step if axis == "v" else self.k_last_shrink_step
    effective_min_bits = _effective_min_bits(self, current_key_value_len, eligible_start, eligible_end, axis, ignore_anchor_floor)
    candidate_mask = bits[eligible_start:eligible_end] > effective_min_bits[eligible_start:eligible_end]
    state = getattr(self, "progressive_state", None) or {}
    if bool(state.get("single_step_shrink_cooldown", True)) and not ignore_step_cooldown:
        step = int(current_key_value_len)
        candidate_mask = candidate_mask & (last_shrink_step[eligible_start:eligible_end] != step)
    if not torch.any(candidate_mask):
        return False

    candidate_indices = torch.arange(eligible_start, eligible_end, device=bits.device)[candidate_mask]
    candidate_scores = self.importance_score[candidate_indices]
    candidate_scores = candidate_scores + candidate_indices.float() / max(float(current_key_value_len), 1.0) * 1e-6

    shrink_fraction = (
        state.get("shrink_fraction_high_uncertainty", 0.05)
        if state.get("high_uncertainty", False)
        else state.get("shrink_fraction_low_uncertainty", 0.25)
    )
    n_selected = max(int(state.get("min_shrink_tokens", 1)), int(candidate_indices.numel() * shrink_fraction))
    max_shrink_tokens = int(state.get("max_shrink_tokens", 0))
    if max_shrink_tokens > 0:
        n_selected = min(n_selected, max_shrink_tokens)
    n_selected = min(n_selected, candidate_indices.numel())
    selected_indices = candidate_indices[torch.argsort(candidate_scores)[:n_selected]]

    selected_bits = bits[selected_indices].clone()
    shrunk = False
    for current_bits, next_bits in ((16, 8), (8, 4), (4, 2)):
        bit_mask = selected_bits == current_bits
        if not torch.any(bit_mask):
            continue

        indices = selected_indices[bit_mask]
        indices = indices[int(next_bits) >= effective_min_bits[indices]]
        if indices.numel() == 0:
            continue

        if axis == "v":
            indices = _filter_v_indices_by_kv_gap(self, indices, next_bits)
            if indices.numel() == 0:
                continue

        _quantize_cache_axis(self, past_key_value, indices, axis, next_bits)
        bits[indices] = next_bits
        last_shrink_step[indices] = int(current_key_value_len)
        shrunk = True

    return shrunk


def _shrink_axis_one_step(self, past_key_value, eligible_start, eligible_end, axis):
    bits = self.v_bits if axis == "v" else self.k_bits
    min_bits = self.min_v_bits if axis == "v" else self.min_k_bits
    candidate_mask = bits[eligible_start:eligible_end] > min_bits
    if not torch.any(candidate_mask):
        return False

    candidate_indices = torch.arange(eligible_start, eligible_end, device=bits.device)[candidate_mask]
    current_bits = int(bits[candidate_indices].max().item())
    next_bits = max(current_bits // 2, int(min_bits))
    indices = candidate_indices[bits[candidate_indices] > next_bits]
    if indices.numel() == 0:
        return False

    _quantize_cache_axis(self, past_key_value, indices, axis, next_bits)
    bits[indices] = next_bits
    return True


def _filter_v_indices_by_kv_gap(self, indices, next_v_bits):
    max_gap = int(getattr(self, "max_kv_bit_gap", 1))
    if max_gap < 0:
        return indices

    k_levels = _bit_levels(self.k_bits[indices])
    next_v_level = _bit_level_value(int(next_v_bits))
    keep_mask = (k_levels - next_v_level) <= max_gap
    return indices[keep_mask]


def _quantize_cache_axis(self, past_key_value, indices, axis, next_bits):
    with torch.no_grad():
        cache = past_key_value.value_cache if axis == "v" else past_key_value.key_cache
        cache_tensor = cache[self.layer_idx]
        cache_tensor[..., indices, :] = QUANTIZERS[int(next_bits)](cache_tensor[..., indices, :])


def _bit_levels(bits):
    levels = torch.zeros_like(bits, dtype=torch.int32)
    levels = torch.where(bits >= 16, torch.full_like(levels, 4), levels)
    levels = torch.where(bits == 8, torch.full_like(levels, 3), levels)
    levels = torch.where(bits == 4, torch.full_like(levels, 2), levels)
    levels = torch.where(bits == 2, torch.full_like(levels, 1), levels)
    return levels


def _bit_level_value(n_bits):
    if n_bits >= 16:
        return 4
    if n_bits == 8:
        return 3
    if n_bits == 4:
        return 2
    if n_bits == 2:
        return 1
    return 0


def _bit_histogram(bits):
    result = {}
    if bits is None:
        return result

    for n_bits in (16, 8, 4, 2, 1):
        count = int((bits == n_bits).sum().item())
        if count:
            result[str(n_bits)] = count
    return result


def _is_over_layer_budget(self, current_key_value_len):
    tolerance = float(getattr(self, "budget_tolerance_mb", 0.0))
    return estimate_kv_memory_mb(self, current_key_value_len) > float(self.kv_budget) + tolerance


def _raise_budget_error(self, current_key_value_len):
    raise MemoryError(
        "The KV cache cannot fit the layer budget with the current K/V bit floors. "
        f"Layer budget: {self.kv_budget} MB, current cache: {estimate_kv_memory_mb(self, current_key_value_len):.4f} MB, "
        f"tolerance: {float(getattr(self, 'budget_tolerance_mb', 0.0))} MB, "
        f"min_k_bits: {self.min_k_bits}, min_v_bits: {self.min_v_bits}."
    )
