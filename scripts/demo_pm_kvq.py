import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pm_kvq.quantization.methods.pm_kvq.apply_pmkvq import apply_fake_pmkvq, apply_real_pmkvq
from pm_kvq.utils.chatbot import chat

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str, help="Path to the model")

parser.add_argument("--backend", help="Backend to implement PM-KVQ", type=str, default="fake", choices=["fake", "real"])
parser.add_argument("--rep_scales", help="Path to reparameterization scales", type=str, default=None)
parser.add_argument("--kv_budgets", help="Path to KV Cache budgets", type=str)
parser.add_argument("--n_sink_token", help="Number of sink tokens", type=int, default=1)
parser.add_argument("--n_sink_token_bits", help="Bit-width of sink tokens", type=int, default=16)
parser.add_argument("--n_window_token", help="Number of tokens in sliding window", type=int, default=128)
parser.add_argument("--n_window_token_bits", help="Bit-width of tokens in sliding window", type=int, default=16)
parser.add_argument("--n_init_kv_bits", help="Initial bit-width of KV Cache", type=int, default=16)
parser.add_argument("--progressive_policy", type=str, default="importance")
parser.add_argument("--revisit_weight", type=float, default=1.0)
parser.add_argument("--revisit_threshold", type=float, default=0.01)
parser.add_argument("--attention_ema_decay", type=float, default=0.9)
parser.add_argument("--entropy_threshold", type=float, default=3.0)
parser.set_defaults(adaptive_entropy=False)
parser.add_argument("--adaptive_entropy", dest="adaptive_entropy", action="store_true")
parser.add_argument("--no_adaptive_entropy", dest="adaptive_entropy", action="store_false")
parser.add_argument("--entropy_std_alpha", type=float, default=1.5)
parser.add_argument("--entropy_min_threshold", type=float, default=0.5)
parser.add_argument("--entropy_ema_decay", type=float, default=0.95)
parser.add_argument("--entropy_warmup_steps", type=int, default=16)
parser.add_argument("--shrink_fraction_low_uncertainty", type=float, default=0.05)
parser.add_argument("--shrink_fraction_high_uncertainty", type=float, default=0.01)
parser.add_argument("--max_shrink_tokens", type=int, default=0)
parser.set_defaults(single_step_shrink_cooldown=False)
parser.add_argument("--single_step_shrink_cooldown", dest="single_step_shrink_cooldown", action="store_true")
parser.add_argument("--no_single_step_shrink_cooldown", dest="single_step_shrink_cooldown", action="store_false")
parser.add_argument("--importance_block_size", type=int, default=32)
parser.add_argument("--anchor_keep_ratio", type=float, default=0.0)
parser.add_argument("--anchor_min_k_bits", type=int, default=8)
parser.add_argument("--anchor_min_v_bits", type=int, default=8)
parser.add_argument("--min_k_bits", type=int, default=4)
parser.add_argument("--min_v_bits", type=int, default=4)
parser.add_argument("--max_kv_bit_gap", type=int, default=1)
parser.add_argument("--n_protected_prompt_tokens", type=int, default=-1)
parser.add_argument("--n_protected_generated_tokens", type=int, default=None)
parser.add_argument("--generated_protection_mode", type=str, default="soft", choices=["soft", "hard", "off"])
parser.add_argument("--generated_protection_scope", type=str, default="prefix", choices=["prefix", "history", "hybrid"])
parser.add_argument("--generated_protection_keep_ratio", type=float, default=0.25)
parser.add_argument("--generated_protection_prefix_blocks", type=int, default=2)
parser.add_argument("--generated_protection_min_blocks", type=int, default=1)
parser.add_argument("--generated_protection_max_blocks", type=int, default=0)
parser.add_argument("--generated_protection_min_k_bits", type=int, default=8)
parser.add_argument("--generated_protection_min_v_bits", type=int, default=8)

args = parser.parse_args()
args_dict = vars(args)
method_kwargs = {key: args_dict[key] for key in args_dict if key not in ["model_path"]}
generation_kwargs = {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 32768, "do_sample": True}

model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto", torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(args.model_path)

with open("datasets/aime/aime_2024_I/problems/8.tex") as f:
    text = f.read()
text = f"{text}\nPlease reason step by step, and put your final answer within \\boxed{{}}."

backend = method_kwargs.pop("backend")
if backend == "fake":
    apply_fake_pmkvq(model, **method_kwargs)
elif backend == "real":
    apply_real_pmkvq(model, **method_kwargs)

torch.manual_seed(42)
chat(model, tokenizer, text, print_response=True, **generation_kwargs)
