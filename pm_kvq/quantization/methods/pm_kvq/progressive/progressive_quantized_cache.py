from typing import List, Optional, Dict, Any
import torch
from transformers.cache_utils import Cache, CacheConfig

from pm_kvq.quantization.quantizer.quantizer import UntrainableQuantizer
from pm_kvq.quantization.quantizer.pack_funcs import unpack_funcs, pack_funcs


class ProgressiveQuantizedCacheConfig(CacheConfig):
    def __init__(
            self,
            kv_budgets,
            n_sink_token=1,
            n_sink_token_bits=16,
            n_window_token=128,
            n_window_token_bits=16,
            n_init_kv_bits=16,
            progressive_state=None,
    ):
        self.kv_budgets = kv_budgets
        self.n_sink_token = n_sink_token
        self.n_sink_token_bits = n_sink_token_bits
        self.n_window_token = n_window_token
        self.n_window_token_bits = n_window_token_bits
        self.n_init_kv_bits = n_init_kv_bits
        self.progressive_state = progressive_state


class ProgressiveQuantizedCache(Cache):
    def __init__(self, cache_config: ProgressiveQuantizedCacheConfig):
        super().__init__()
        self.kv_budgets = cache_config.kv_budgets
        self.n_sink_token = cache_config.n_sink_token
        self.n_sink_token_bits = cache_config.n_sink_token_bits
        self.n_window_token = cache_config.n_window_token
        self.n_window_token_bits = cache_config.n_window_token_bits
        self.n_init_kv_bits = cache_config.n_init_kv_bits
        self.progressive_state = cache_config.progressive_state  # 方案 3 的开关

        self.n_kv_bits = []
        self.quantizers = {
            b: UntrainableQuantizer(n_bits=b, granularity="per_group", symmetric=False, group_size=128,
                                    round_zeros=False, pack=True)
            for b in [16, 8, 4, 2, 1]
        }

        # 方案 1 & 2：重要性追踪器
        self.importance_scores = []  # 累计 Attention Mass
        self.revisit_freq = []  # 回看频率

        # 存储结构
        self.sink_token_key_cache, self.sink_token_value_cache = [], []
        self.window_token_key_cache, self.window_token_value_cache = [], []
        self.key_cache, self.key_scales, self.key_zeros = [], [], []
        self.value_cache, self.value_scales, self.value_zeros = [], [], []

        self.n_sink_token_in_memory = []
        self.n_window_token_in_memory = []

    def _ensure_layer_state(self, layer_idx, device):
        while len(self.n_sink_token_in_memory) <= layer_idx:
            self.n_sink_token_in_memory.append(0)
            self.n_window_token_in_memory.append(0)
            self.n_kv_bits.append(self.n_init_kv_bits)
            self.importance_scores.append(torch.zeros(0, device=device))
            self.revisit_freq.append(torch.zeros(0, device=device))
            # 初始化各类 Cache 列表... (此处省略重复的 list.append(empty_tensor))

    def update_importance(self, layer_idx, attn_weights):
        """
        [方案 1 & 2 实装] 供 Forward Hook 调用
        attn_weights: [num_heads, 1, num_tokens]
        """
        self._ensure_layer_state(layer_idx, attn_weights.device)
        # 这里的 num_tokens 包含 Sink + Core + Window
        avg_weights = attn_weights.mean(dim=0).squeeze()  # [num_tokens]

        # 同步评分长度
        if self.importance_scores[layer_idx].shape[0] < avg_weights.shape[0]:
            diff = avg_weights.shape[0] - self.importance_scores[layer_idx].shape[0]
            self.importance_scores[layer_idx] = torch.cat(
                [self.importance_scores[layer_idx], torch.zeros(diff, device=avg_weights.device)])
            self.revisit_freq[layer_idx] = torch.cat(
                [self.revisit_freq[layer_idx], torch.zeros(diff, device=avg_weights.device)])

        # 1. 累计关注度 (Attention Mass)
        self.importance_scores[layer_idx] += avg_weights
        # 2. 统计回看频率 (Revisit Frequency): 关注度高于平均值即视为回看
        self.revisit_freq[layer_idx] += (avg_weights > (1.0 / avg_weights.shape[0])).float()

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # 1. 解量化用于 Attention 计算
        past_key, past_value = self.dequantize(layer_idx, key_states.device)

        # 2. 正常量化并存入 Window (逻辑同前)
        self.quantize(key_states, value_states, layer_idx)

        # 3. [方案 3 实装]：检查不确定性触发器
        # 如果模型处于犹豫状态 (High Entropy)，暂停本轮压缩
        if not self.progressive_state.get("high_uncertainty", False):
            self._apply_smart_shrink(layer_idx)

        return torch.cat([past_key, key_states], dim=-2), torch.cat([past_value, value_states], dim=-2)

    def _apply_smart_shrink(self, layer_idx):
        """
        综合重要性评分的阶梯式降比特
        """
        mem = self._estimate_layer_memory(layer_idx)
        if mem <= self.kv_budgets[layer_idx] or self.n_kv_bits[layer_idx] <= 2:
            return

        # 计算综合重要性分数
        # 我们只针对 Core 区域 (key_cache) 进行评分，避开 Sink 和 Window
        n_sink = self.n_sink_token_in_memory[layer_idx]
        n_core = self.key_cache[layer_idx].shape[-2]