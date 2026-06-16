import sys
import os

# 1. 强行注入项目根目录，确保 import 成功
ROOT_DIR = "/root/PM-KVQ-main"
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pm_kvq.quantization.methods.quant_wrapper import quantize_model
from pm_kvq.evaluation.eval_wrapper import evaluate_model


def load_scaled_kv_budgets(path, scale):
    budgets = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(budgets, torch.Tensor):
        budgets = budgets.detach().cpu().tolist()
    return [float(budget) * scale for budget in budgets]


parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str)
parser.add_argument("--output_path", type=str)
parser.add_argument("--benchmark", type=str, default="aime", choices=["aime", "cmimc", "livecodebench"])
parser.add_argument("--version", type=str, default="2024")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=30)
parser.add_argument("--n_responses", type=int, default=16)
parser.add_argument("--method", type=str, default="pm-kvq", choices=["original", "pm-kvq", "rtn", "kivi", "rotatekv", "mikv"])
parser.add_argument("--max_new_tokens", type=int, default=32768)
parser.add_argument("--temperature", type=float, default=0.6)
parser.add_argument("--top_p", type=float, default=0.95)
parser.add_argument("--no_sample", action="store_true")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--trust_remote_code", action="store_true")

args, unknown = parser.parse_known_args()

if args.method == "pm-kvq":
    parser.add_argument("--backend", type=str, default="real")
    parser.add_argument("--rep_scales", type=str, default=None)
    parser.add_argument("--kv_budgets", type=str, default=None)
    parser.add_argument("--budget_scale", type=float, default=1.0)
    # --- 补全缺失参数 ---
    parser.add_argument("--progressive_policy", type=str, default="importance")
    parser.add_argument("--n_sink_token", type=int, default=1)
    parser.add_argument("--n_window_token", type=int, default=128)
    parser.add_argument("--n_sink_token_bits", type=int, default=16)
    parser.add_argument("--n_window_token_bits", type=int, default=16)
    parser.add_argument("--n_init_kv_bits", type=int, default=16)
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
    parser.add_argument("--protection_budget_threshold", type=float, default=0.1)
    parser.add_argument("--low_budget_protected_generated_tokens", type=int, default=256)
    parser.add_argument("--high_budget_protected_generated_tokens", type=int, default=128)
    parser.add_argument("--generated_protection_mode", type=str, default="soft", choices=["soft", "hard", "off"])
    parser.add_argument("--generated_protection_scope", type=str, default="prefix", choices=["prefix", "history", "hybrid"])
    parser.add_argument("--generated_protection_keep_ratio", type=float, default=0.25)
    parser.add_argument("--generated_protection_prefix_blocks", type=int, default=2)
    parser.add_argument("--generated_protection_min_blocks", type=int, default=1)
    parser.add_argument("--generated_protection_max_blocks", type=int, default=0)
    parser.add_argument("--generated_protection_min_k_bits", type=int, default=8)
    parser.add_argument("--generated_protection_min_v_bits", type=int, default=8)
    parser.add_argument("--shrink_fraction_low_uncertainty", type=float, default=0.05)
    parser.add_argument("--shrink_fraction_high_uncertainty", type=float, default=0.01)
    parser.add_argument("--min_shrink_tokens", type=int, default=1)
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
    parser.add_argument("--budget_tolerance_mb", type=float, default=0.01)

args = parser.parse_args()
if args.method == "pm-kvq" and args.n_protected_generated_tokens is None:
    if float(args.budget_scale) < float(args.protection_budget_threshold):
        args.n_protected_generated_tokens = int(args.low_budget_protected_generated_tokens)
    else:
        args.n_protected_generated_tokens = int(args.high_budget_protected_generated_tokens)
args_dict = vars(args)

generation_arg_names = ["max_new_tokens", "temperature", "top_p", "no_sample", "trust_remote_code", "resume"]
method_exclude_names = ["model_path", "output_path", "seed", "benchmark", "version", "start", "end", "n_responses", "method"] + generation_arg_names
method_kwargs = {k: v for k, v in args_dict.items() if k not in method_exclude_names}
evaluate_kwargs = {k: v for k, v in args_dict.items() if k in ["output_path", "seed", "version", "start", "end", "n_responses", "resume"]}
generation_kwargs = {
    "temperature": args.temperature if not args.no_sample else None,
    "top_p": args.top_p if not args.no_sample else None,
    "max_new_tokens": args.max_new_tokens,
    "do_sample": not args.no_sample,
}

if args.method == "pm-kvq" and method_kwargs.get("budget_scale", 1.0) != 1.0:
    method_kwargs["kv_budgets"] = load_scaled_kv_budgets(method_kwargs["kv_budgets"], method_kwargs["budget_scale"])

model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=args.trust_remote_code,
)
tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)

# 注入配置
if args.method == "pm-kvq":
    model.config.kv_budgets_path = args.kv_budgets

quantize_model(model, args.method, method_kwargs)
evaluate_model(model, tokenizer, args.benchmark, evaluate_kwargs, generation_kwargs)
