import argparse
import gc
import json
import os
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="aime", choices=["aime", "cmimc", "livecodebench"])
    parser.add_argument("--version", type=str, default="2024")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1)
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
    parser.add_argument("--ours_min_k_bits", type=int, default=4)
    parser.add_argument("--ours_min_v_bits", type=int, default=4)
    parser.add_argument("--ours_max_kv_bit_gap", type=int, default=1)
    parser.add_argument("--ours_protected_prompt_tokens", type=int, default=-1)
    parser.add_argument("--ours_protected_generated_tokens", type=int, default=None)
    parser.add_argument("--budget_tolerance_mb", type=float, default=0.01)
    parser.add_argument("--baseline_min_k_bits", type=int, default=2)
    parser.add_argument("--baseline_min_v_bits", type=int, default=2)
    parser.add_argument("--baseline_protected_prompt_tokens", type=int, default=0)
    parser.add_argument("--baseline_protected_generated_tokens", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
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
    output_paths = make_output_paths(args.output_path)

    runs = [
        {
            "label": "pmkvq_time",
            "progressive_policy": "time",
            "min_k_bits": args.baseline_min_k_bits,
            "min_v_bits": args.baseline_min_v_bits,
            "n_protected_prompt_tokens": args.baseline_protected_prompt_tokens,
            "n_protected_generated_tokens": args.baseline_protected_generated_tokens,
            "output_path": output_paths["baseline"],
        },
        {
            "label": "ours_importance",
            "progressive_policy": "importance",
            "min_k_bits": args.ours_min_k_bits,
            "min_v_bits": args.ours_min_v_bits,
            "max_kv_bit_gap": args.ours_max_kv_bit_gap,
            "n_protected_prompt_tokens": args.ours_protected_prompt_tokens,
            "n_protected_generated_tokens": resolve_budget_aware_protection(args.ours_protected_generated_tokens, args),
            "output_path": output_paths["ours"],
        },
    ]

    summary = load_existing_summary(output_paths["summary"]) if args.resume else {"runs": []}
    completed_labels = {
        run.get("label")
        for run in summary.get("runs", [])
        if is_run_complete(run, args)
    }
    for run in runs:
        if args.resume and run["label"] in completed_labels:
            print("\n=== Skipping completed {} ===".format(run["label"]))
            continue

        run_summary = run_once(args, run)
        summary["runs"] = [existing for existing in summary.get("runs", []) if existing.get("label") != run["label"]]
        summary["runs"].append(run_summary)
        print_run_summary(run_summary)
        save_summary(output_paths["summary"], summary)

    print("\nSaved smoke summary to {}".format(output_paths["summary"]))


def make_output_paths(output_path):
    output_dir = os.path.dirname(output_path)
    if output_dir == "":
        output_dir = "."
    base_name = os.path.basename(output_path)
    stem, ext = os.path.splitext(base_name)
    if ext == "":
        ext = ".json"
    return {
        "baseline": os.path.join(output_dir, "{}_pmkvq_time{}".format(stem, ext)),
        "ours": os.path.join(output_dir, "{}_ours_importance{}".format(stem, ext)),
        "summary": os.path.join(output_dir, "{}_summary.json".format(stem)),
    }


def resolve_budget_aware_protection(value, args):
    if value is not None:
        return int(value)
    if float(args.budget_scale) < float(args.protection_budget_threshold):
        return int(args.low_budget_protected_generated_tokens)
    return int(args.high_budget_protected_generated_tokens)


def load_existing_summary(path):
    if not os.path.exists(path):
        return {"runs": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        if not isinstance(summary, dict) or not isinstance(summary.get("runs"), list):
            return {"runs": []}
        return summary
    except (OSError, json.JSONDecodeError):
        return {"runs": []}


def save_summary(path, summary):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary_path = path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(temporary_path, path)


def is_run_complete(run, args, expected_label=None):
    if not isinstance(run, dict):
        return False
    if expected_label is not None and run.get("label") != expected_label:
        return False

    expected_meta = {
        "benchmark": args.benchmark,
        "version": str(args.version),
        "seed": int(args.seed),
        "start": int(args.start),
        "end": int(args.end),
        "n_responses": int(args.n_responses),
        "max_new_tokens": int(args.max_new_tokens),
    }
    for key, expected in expected_meta.items():
        actual = run.get(key)
        if actual is None:
            return False
        if key == "version":
            if str(actual) != expected:
                return False
        elif key == "benchmark":
            if actual != expected:
                return False
        elif int(actual) != expected:
            return False

    expected_records = max(0, int(args.end) - int(args.start)) * int(args.n_responses)
    actual_records = int((run.get("output_report") or {}).get("n_records", 0) or 0)
    return actual_records >= expected_records


def run_once(args, run):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pm_kvq.evaluation.eval_wrapper import evaluate_model
    from pm_kvq.quantization.methods.pm_kvq.progressive.importance_schedule import collect_pmkvq_model_stats
    from pm_kvq.quantization.methods.quant_wrapper import quantize_model

    existing_report = load_output_report(run["output_path"], max_new_tokens=args.max_new_tokens) if args.resume else {}
    resumed_from_records = int(existing_report.get("n_records", 0) or 0)
    print("\n=== Running {} ===".format(run["label"]))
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
        "progressive_policy": run["progressive_policy"],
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
        "min_k_bits": run["min_k_bits"],
        "min_v_bits": run["min_v_bits"],
        "max_kv_bit_gap": run.get("max_kv_bit_gap", -1),
        "importance_block_size": args.importance_block_size,
        "anchor_keep_ratio": args.anchor_keep_ratio,
        "anchor_min_k_bits": args.anchor_min_k_bits,
        "anchor_min_v_bits": args.anchor_min_v_bits,
        "n_protected_prompt_tokens": run.get("n_protected_prompt_tokens", 0),
        "n_protected_generated_tokens": run.get("n_protected_generated_tokens", 0),
        "force_eager_attention": not args.no_force_eager_attention,
        "budget_tolerance_mb": args.budget_tolerance_mb,
        "pmkvq_track_stats": True,
    }

    quantize_model(model, "pm-kvq", method_kwargs)

    evaluate_kwargs = {
        "output_path": run["output_path"],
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
    output_report = load_output_report(run["output_path"], max_new_tokens=args.max_new_tokens)
    if accuracy is None:
        accuracy = output_report["accuracy"]
    elapsed = time.time() - start_time
    stats = collect_pmkvq_model_stats(model)
    add_quantization_flags(stats)

    run_summary = {
        "label": run["label"],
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
        "progressive_policy": run["progressive_policy"],
        "force_eager_attention": not args.no_force_eager_attention,
        "n_protected_prompt_tokens": run.get("n_protected_prompt_tokens", 0),
        "n_protected_generated_tokens": run.get("n_protected_generated_tokens", 0),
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
        "output_path": run["output_path"],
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


def get_torch_dtype(name, torch):
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def load_scaled_kv_budgets(path, scale, torch):
    if scale == 1.0:
        return path

    budgets = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(budgets, torch.Tensor):
        budgets = budgets.detach().cpu().tolist()
    return [float(budget) * scale for budget in budgets]


def print_run_summary(run_summary):
    logical = run_summary["logical_kv"]
    print(
        "[{}] acc={} elapsed={:.1f}s logical_last={:.3f}MB logical_peak_sum={:.3f}MB budget_sum={:.3f}MB".format(
            run_summary["label"],
            run_summary["accuracy"],
            run_summary["elapsed_sec"],
            logical["total_logical_kv_last_mb"],
            logical["total_logical_kv_peak_mb"],
            logical["total_budget_mb"],
        )
    )
    print(
        "  triggered_quantization={} non16(K/V)={:.4f}/{:.4f}".format(
            logical.get("triggered_quantization", False),
            logical.get("k_non16_fraction", 0.0),
            logical.get("v_non16_fraction", 0.0),
        )
    )
    output_report = run_summary.get("output_report", {})
    print(
        "  records={} errors={} truncated={} avg_out={}".format(
            output_report.get("n_records", 0),
            output_report.get("n_errors", 0),
            output_report.get("n_truncated", 0),
            _format_optional_float(output_report.get("avg_output_len")),
        )
    )
    state = logical.get("progressive_state", {})
    if state:
        print(
            "  entropy updates={} mean={:.4f} max={:.4f} high_uncertainty={} high_updates={} threshold_eff={:.4f}".format(
                state.get("entropy_updates", 0),
                state.get("entropy_mean", 0.0) or 0.0,
                state.get("entropy_max", 0.0) or 0.0,
                state.get("high_uncertainty", False),
                state.get("high_uncertainty_updates", 0),
                state.get("entropy_threshold_effective", 0.0) or 0.0,
            )
        )

    for layer in logical["layers"][:3]:
        print(
            "  layer {:02d}: K {} | V {} | protected {} | anchors {}/{} | gen_soft {}/{} prefix {}/{} history {}/{} cand {} | last {:.3f}/{:.3f} MB".format(
                layer["layer_idx"],
                layer["k_bits"],
                layer["v_bits"],
                layer.get("protected_prefix_len", 0),
                layer.get("anchor_token_count", 0),
                layer.get("anchor_block_count", 0),
                layer.get("generated_protection_token_count", 0),
                layer.get("generated_protection_block_count", 0),
                layer.get("generated_protection_prefix_token_count", 0),
                layer.get("generated_protection_prefix_block_count", 0),
                layer.get("generated_protection_history_token_count", 0),
                layer.get("generated_protection_history_block_count", 0),
                layer.get("generated_protection_candidate_token_count", 0),
                layer["logical_kv_last_mb"],
                layer["budget_mb"],
            )
        )


def load_output_report(output_path, max_new_tokens=None):
    report = {
        "accuracy": None,
        "n_records": 0,
        "n_errors": 0,
        "n_truncated": 0,
        "avg_output_len": None,
        "max_output_len": None,
        "n_timed_records": 0,
        "total_recorded_elapsed_sec": None,
        "avg_recorded_elapsed_sec": None,
        "timing_complete": False,
        "records": [],
    }
    if not os.path.exists(output_path):
        return report
    with open(output_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not data:
        return report

    report["n_records"] = len(data)
    report["n_errors"] = sum(1 for item in data.values() if "error" in item)
    judgements = [bool(item.get("judgement", False)) for item in data.values()]
    if judgements:
        report["accuracy"] = sum(judgements) / len(judgements)

    output_lens = []
    elapsed_values = []
    for key, item in data.items():
        output_len = int(item.get("output_len", 0) or 0)
        output_lens.append(output_len)
        if item.get("elapsed_sec") is not None:
            elapsed_values.append(float(item["elapsed_sec"]))
        is_truncated = max_new_tokens is not None and output_len >= int(max_new_tokens)
        if is_truncated:
            report["n_truncated"] += 1
        report["records"].append(
            {
                "id": key,
                "judgement": bool(item.get("judgement", False)),
                "gold": item.get("gold"),
                "response_answer": item.get("response_answer"),
                "input_len": item.get("input_len"),
                "output_len": output_len,
                "elapsed_sec": item.get("elapsed_sec"),
                "truncated": bool(is_truncated),
            }
        )

    if output_lens:
        report["avg_output_len"] = sum(output_lens) / len(output_lens)
        report["max_output_len"] = max(output_lens)
    if elapsed_values:
        report["n_timed_records"] = len(elapsed_values)
        report["total_recorded_elapsed_sec"] = sum(elapsed_values)
        report["avg_recorded_elapsed_sec"] = sum(elapsed_values) / len(elapsed_values)
        report["timing_complete"] = len(elapsed_values) == len(data)
    return report


def _format_optional_float(value):
    if value is None:
        return "None"
    return "{:.1f}".format(float(value))


def add_quantization_flags(stats):
    total_k = 0
    total_v = 0
    non16_k = 0
    non16_v = 0

    for layer in stats["layers"]:
        k_bits = layer.get("k_bits", {})
        v_bits = layer.get("v_bits", {})
        layer_total_k = sum(k_bits.values())
        layer_total_v = sum(v_bits.values())
        layer_non16_k = layer_total_k - int(k_bits.get("16", 0))
        layer_non16_v = layer_total_v - int(v_bits.get("16", 0))

        layer["k_non16_fraction"] = layer_non16_k / layer_total_k if layer_total_k else 0.0
        layer["v_non16_fraction"] = layer_non16_v / layer_total_v if layer_total_v else 0.0

        total_k += layer_total_k
        total_v += layer_total_v
        non16_k += layer_non16_k
        non16_v += layer_non16_v

    stats["k_non16_fraction"] = non16_k / total_k if total_k else 0.0
    stats["v_non16_fraction"] = non16_v / total_v if total_v else 0.0
    stats["triggered_quantization"] = non16_k > 0 or non16_v > 0


if __name__ == "__main__":
    main()
