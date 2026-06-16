import argparse
import gc
import json
import os
import time

from smoke_pmkvq_compare import (
    add_quantization_flags,
    get_torch_dtype,
    is_run_complete,
    load_existing_summary,
    load_output_report,
    load_scaled_kv_budgets,
    print_run_summary,
    resolve_budget_aware_protection,
    save_summary,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="aime", choices=["aime", "cmimc", "livecodebench"])
    parser.add_argument("--version", type=str, default="2024")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--n_responses", type=int, default=1)
    parser.add_argument("--backend", type=str, default="fake", choices=["fake", "real"])
    parser.add_argument("--rep_scales", type=str, required=True)
    parser.add_argument("--kv_budgets", type=str, required=True)
    parser.add_argument("--budget_scale", type=float, default=1.0)
    parser.add_argument("--n_sink_token", type=int, default=1)
    parser.add_argument("--n_sink_token_bits", type=int, default=16)
    parser.add_argument("--n_window_token", type=int, default=128)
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
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--no_sample", action="store_true")
    parser.add_argument("--no_force_eager_attention", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    return parser.parse_args()


def main():
    args = parse_args()
    summary_path = make_summary_path(args.output_path)
    existing_runs = load_existing_summary(summary_path).get("runs", [])
    if args.resume and any(is_run_complete(run, args, "ours_importance") for run in existing_runs):
        print("Skipping completed ours_importance run: {}".format(summary_path))
        return

    run_summary = run_once(args)
    print_run_summary(run_summary)

    save_summary(summary_path, {"runs": [run_summary]})

    print("\nSaved ours-only smoke summary to {}".format(summary_path))


def make_summary_path(output_path):
    output_dir = os.path.dirname(output_path) or "."
    stem, _ = os.path.splitext(os.path.basename(output_path))
    return os.path.join(output_dir, "{}_summary.json".format(stem))


def run_once(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pm_kvq.evaluation.eval_wrapper import evaluate_model
    from pm_kvq.quantization.methods.pm_kvq.progressive.importance_schedule import collect_pmkvq_model_stats
    from pm_kvq.quantization.methods.quant_wrapper import quantize_model

    existing_report = load_output_report(args.output_path, max_new_tokens=args.max_new_tokens) if args.resume else {}
    resumed_from_records = int(existing_report.get("n_records", 0) or 0)
    print("\n=== Running ours_importance ===")
    dtype = get_torch_dtype(args.torch_dtype, torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    model_kwargs = {
        "device_map": "auto",
        "torch_dtype": dtype,
        "trust_remote_code": args.trust_remote_code,
    }
    if not args.no_force_eager_attention:
        model_kwargs["attn_implementation"] = "eager"
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
    except TypeError:
        model_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
        if not args.no_force_eager_attention and hasattr(model.config, "_attn_implementation"):
            model.config._attn_implementation = "eager"

    method_kwargs = {
        "backend": args.backend,
        "rep_scales": args.rep_scales,
        "kv_budgets": load_scaled_kv_budgets(args.kv_budgets, args.budget_scale, torch),
        "budget_scale": args.budget_scale,
        "n_sink_token": args.n_sink_token,
        "n_sink_token_bits": args.n_sink_token_bits,
        "n_window_token": args.n_window_token,
        "n_window_token_bits": args.n_window_token_bits,
        "n_init_kv_bits": args.n_init_kv_bits,
        "progressive_policy": "importance",
        "revisit_weight": args.revisit_weight,
        "revisit_threshold": args.revisit_threshold,
        "attention_ema_decay": args.attention_ema_decay,
        "entropy_threshold": args.entropy_threshold,
        "adaptive_entropy": args.adaptive_entropy,
        "entropy_std_alpha": args.entropy_std_alpha,
        "entropy_min_threshold": args.entropy_min_threshold,
        "entropy_ema_decay": args.entropy_ema_decay,
        "entropy_warmup_steps": args.entropy_warmup_steps,
        "protection_budget_threshold": args.protection_budget_threshold,
        "low_budget_protected_generated_tokens": args.low_budget_protected_generated_tokens,
        "high_budget_protected_generated_tokens": args.high_budget_protected_generated_tokens,
        "generated_protection_mode": args.generated_protection_mode,
        "generated_protection_scope": args.generated_protection_scope,
        "generated_protection_keep_ratio": args.generated_protection_keep_ratio,
        "generated_protection_prefix_blocks": args.generated_protection_prefix_blocks,
        "generated_protection_min_blocks": args.generated_protection_min_blocks,
        "generated_protection_max_blocks": args.generated_protection_max_blocks,
        "generated_protection_min_k_bits": args.generated_protection_min_k_bits,
        "generated_protection_min_v_bits": args.generated_protection_min_v_bits,
        "shrink_fraction_low_uncertainty": args.shrink_fraction_low_uncertainty,
        "shrink_fraction_high_uncertainty": args.shrink_fraction_high_uncertainty,
        "min_shrink_tokens": args.min_shrink_tokens,
        "max_shrink_tokens": args.max_shrink_tokens,
        "single_step_shrink_cooldown": args.single_step_shrink_cooldown,
        "min_k_bits": args.min_k_bits,
        "min_v_bits": args.min_v_bits,
        "max_kv_bit_gap": args.max_kv_bit_gap,
        "importance_block_size": args.importance_block_size,
        "anchor_keep_ratio": args.anchor_keep_ratio,
        "anchor_min_k_bits": args.anchor_min_k_bits,
        "anchor_min_v_bits": args.anchor_min_v_bits,
        "n_protected_prompt_tokens": args.n_protected_prompt_tokens,
        "n_protected_generated_tokens": resolve_budget_aware_protection(args.n_protected_generated_tokens, args),
        "force_eager_attention": not args.no_force_eager_attention,
        "budget_tolerance_mb": args.budget_tolerance_mb,
        "pmkvq_track_stats": True,
    }
    quantize_model(model, "pm-kvq", method_kwargs)

    evaluate_kwargs = {
        "output_path": args.output_path,
        "seed": args.seed,
        "version": args.version,
        "start": args.start,
        "end": args.end,
        "n_responses": args.n_responses,
        "resume": args.resume,
    }
    generation_kwargs = {
        "temperature": args.temperature if not args.no_sample else None,
        "top_p": args.top_p if not args.no_sample else None,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": not args.no_sample,
    }

    start_time = time.time()
    accuracy = evaluate_model(model, tokenizer, args.benchmark, evaluate_kwargs, generation_kwargs)
    output_report = load_output_report(args.output_path, max_new_tokens=args.max_new_tokens)
    if accuracy is None:
        accuracy = output_report["accuracy"]
    elapsed = time.time() - start_time

    stats = collect_pmkvq_model_stats(model)
    add_quantization_flags(stats)

    run_summary = {
        "label": "ours_importance",
        "benchmark": args.benchmark,
        "version": args.version,
        "seed": args.seed,
        "start": args.start,
        "end": args.end,
        "n_responses": args.n_responses,
        "max_new_tokens": args.max_new_tokens,
        "resume": args.resume,
        "resumed_from_records": resumed_from_records,
        "evaluated_records_this_invocation": max(0, int(output_report.get("n_records", 0) or 0) - resumed_from_records),
        "stats_partial_due_to_resume": resumed_from_records > 0,
        "progressive_policy": "importance",
        "force_eager_attention": not args.no_force_eager_attention,
        "n_protected_prompt_tokens": args.n_protected_prompt_tokens,
        "n_protected_generated_tokens": method_kwargs["n_protected_generated_tokens"],
        "budget_scale": args.budget_scale,
        "protection_budget_threshold": args.protection_budget_threshold,
        "generated_protection_mode": args.generated_protection_mode,
        "generated_protection_scope": args.generated_protection_scope,
        "generated_protection_keep_ratio": args.generated_protection_keep_ratio,
        "generated_protection_prefix_blocks": args.generated_protection_prefix_blocks,
        "generated_protection_min_blocks": args.generated_protection_min_blocks,
        "generated_protection_max_blocks": args.generated_protection_max_blocks,
        "generated_protection_min_k_bits": args.generated_protection_min_k_bits,
        "generated_protection_min_v_bits": args.generated_protection_min_v_bits,
        "output_path": args.output_path,
        "accuracy": accuracy,
        "output_report": output_report,
        "elapsed_sec": elapsed,
        "logical_kv": stats,
    }

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return run_summary


if __name__ == "__main__":
    main()
