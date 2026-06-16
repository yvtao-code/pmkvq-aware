from typing import Callable, Optional, Tuple

import torch
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb, eager_attention_forward, logger

from pm_kvq.quantization.methods.pm_kvq.progressive.importance_schedule import (
    apply_importance_aware_shrink,
    apply_time_aware_shrink,
    estimate_kv_memory_mb,
    force_attention_weights,
    get_cache_seq_length,
    prepare_progressive_state,
    record_layer_stats,
    update_importance_stats,
)


def Progressive_Qwen2Attention_forward(
    self: Qwen2Attention,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_value: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if past_key_value is None and "past_key_values" in kwargs:
        past_key_value = kwargs.pop("past_key_values")

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    update_key_value_len = input_shape[-1]

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    sliding_window = None
    if self.config.use_sliding_window and getattr(self.config, "sliding_window", None) is not None and self.layer_idx >= self.config.max_window_layers:
        sliding_window = self.config.sliding_window

    force_attention_weights(self, kwargs)
    attention_interface: Callable = eager_attention_forward
    if self.config._attn_implementation != "eager":
        if kwargs.get("output_attentions", False):
            logger.warning_once("PM-KVQ importance policy requires attention weights; falling back to eager attention.")
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)

    if past_key_value is not None:
        current_key_value_len = get_cache_seq_length(past_key_value, self.layer_idx)
        prepare_progressive_state(self, current_key_value_len, update_key_value_len, hidden_states.device)

        if self.progressive_policy == "importance":
            update_importance_stats(self, attn_weights, current_key_value_len, update_key_value_len)
            if estimate_kv_memory_mb(self, current_key_value_len) > self.kv_budget + float(getattr(self, "budget_tolerance_mb", 0.0)):
                apply_importance_aware_shrink(self, past_key_value, current_key_value_len)
        else:
            if estimate_kv_memory_mb(self, current_key_value_len) > self.kv_budget + float(getattr(self, "budget_tolerance_mb", 0.0)):
                apply_time_aware_shrink(self, past_key_value, current_key_value_len)

        record_layer_stats(self, current_key_value_len)

    return attn_output, attn_weights
