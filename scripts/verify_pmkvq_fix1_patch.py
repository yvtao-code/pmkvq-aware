from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

CHECKS = [
    (
        "PAPER_EXPERIMENTS.md",
        [
            "run_pmkvq_paper_suite.py",
            "aggregate_pmkvq_paper_results.py",
            "same PM-KVQ per-layer budget upper bounds",
        ],
    ),
    (
        "scripts/smoke_pmkvq_compare.py",
        [
            "--ours_protected_prompt_tokens",
            "--baseline_protected_prompt_tokens",
            "resolve_budget_aware_protection",
            "--protection_budget_threshold",
            "--generated_protection_mode",
            "--generated_protection_scope",
            "generated_protection_keep_ratio",
            "generated_protection_prefix_blocks",
            "generated_protection_max_blocks",
            "force_eager_attention",
            "--resume",
            "is_run_complete",
            "total_recorded_elapsed_sec",
            "os.replace",
        ],
    ),
    (
        "scripts/smoke_pmkvq_ours_only.py",
        [
            "--max_new_tokens",
            "--budget_tolerance_mb",
            "--importance_block_size",
            "--adaptive_entropy",
            "--entropy_min_threshold",
            "--max_shrink_tokens",
            "--single_step_shrink_cooldown",
            "--protection_budget_threshold",
            "--generated_protection_mode",
            "--generated_protection_scope",
            "generated_protection_keep_ratio",
            "generated_protection_prefix_blocks",
            "generated_protection_max_blocks",
            "resolve_budget_aware_protection",
            "collect_pmkvq_model_stats",
            "ours_importance",
            "--resume",
            "is_run_complete",
        ],
    ),
    (
        "scripts/evaluation.py",
        [
            "--max_new_tokens",
            "--budget_scale",
            "--budget_tolerance_mb",
            "--importance_block_size",
            "--adaptive_entropy",
            "--entropy_min_threshold",
            "--max_shrink_tokens",
            "--single_step_shrink_cooldown",
            "--protection_budget_threshold",
            "low_budget_protected_generated_tokens",
            "--generated_protection_mode",
            "--generated_protection_scope",
            "generated_protection_keep_ratio",
            "generated_protection_prefix_blocks",
            "generated_protection_max_blocks",
            "load_scaled_kv_budgets",
            "--resume",
        ],
    ),
    (
        "scripts/run_pmkvq_paper_suite.py",
        [
            "paper_configuration",
            "smoke_pmkvq_compare.py",
            "--generated_protection_scope",
            "prefix",
            "--resume",
        ],
    ),
    (
        "scripts/aggregate_pmkvq_paper_results.py",
        [
            "exact_mcnemar_p_two_sided",
            "accuracy_delta_by_experiment",
            "claim_guidance",
            "per_question",
        ],
    ),
    (
        "pm_kvq/evaluation/eval_aime.py",
        [
            "resume=False",
            "_resume_record_matches",
            "elapsed_sec",
            "_save_output",
        ],
    ),
    (
        "pm_kvq/evaluation/eval_cmimc.py",
        [
            "resume=False",
            "_resume_record_matches",
            "elapsed_sec",
            "_save_output",
        ],
    ),
    (
        "pm_kvq/evaluation/eval_livecodebench/eval_livecodebench.py",
        [
            "resume=False",
            "_resume_record_matches",
            "elapsed_sec",
            "_save_output",
        ],
    ),
    (
        "pm_kvq/evaluation/eval_wrapper.py",
        [
            "return eval_aime",
            "return eval_cmimc",
            "return eval_livecodebench_code_generation",
        ],
    ),
    (
        "pm_kvq/quantization/methods/pm_kvq/progressive/importance_schedule.py",
        [
            "def wrap_model_forward_for_entropy",
            "entropy_forward_updates",
            "protected_prefix_len",
            "def _protected_prefix_len",
            "budget_tolerance_mb",
            "def _expand_block_importance",
            "def _refresh_anchor_mask",
            "def _refresh_generated_protection_mask",
            "def _generated_protection_mode",
            "def _generated_protection_scope",
            "def _generated_protection_prefix_blocks",
            "def _generated_protection_max_blocks",
            "def _range_block_scores",
            "def _mark_selected_blocks",
            "def _select_top_blocks",
            "generated_protection_prefix_token_count",
            "generated_protection_history_token_count",
            "generated_protection_token_count",
            "generated_protection_candidate_token_count",
            "adaptive_entropy",
            "entropy_min_threshold",
            "anchor_floor_relaxations",
            "shrink_cooldown_relaxations",
            "single_step_shrink_cooldown",
        ],
    ),
    (
        "pm_kvq/quantization/methods/pm_kvq/progressive/apply_progressive.py",
        [
            "n_protected_prompt_tokens=-1",
            "n_protected_generated_tokens=None",
            "wrap_model_forward_for_entropy(model)",
            "importance_block_size=32",
            "anchor_keep_ratio=0.0",
            "adaptive_entropy=False",
            "entropy_min_threshold=0.5",
            "max_shrink_tokens=0",
            "single_step_shrink_cooldown=False",
            "low_budget_protected_generated_tokens=256",
            "high_budget_protected_generated_tokens=128",
            "resolved_protected_generated_tokens",
            "generated_protection_mode=\"soft\"",
            "generated_protection_scope=\"prefix\"",
            "generated_protection_keep_ratio=0.25",
            "generated_protection_prefix_blocks=2",
            "generated_protection_max_blocks=0",
        ],
    ),
    (
        "pm_kvq/quantization/methods/pm_kvq/apply_pmkvq.py",
        [
            "n_protected_prompt_tokens=-1",
            "n_protected_generated_tokens=None",
            "force_eager_attention",
            "importance_block_size=32",
            "anchor_keep_ratio=0.0",
            "adaptive_entropy=False",
            "entropy_min_threshold=0.5",
            "max_shrink_tokens=0",
            "single_step_shrink_cooldown=False",
            "low_budget_protected_generated_tokens=256",
            "high_budget_protected_generated_tokens=128",
            "def _resolve_protected_generated_tokens",
            "generated_protection_mode=\"soft\"",
            "generated_protection_scope=\"prefix\"",
            "generated_protection_keep_ratio=0.25",
            "generated_protection_prefix_blocks=2",
            "generated_protection_max_blocks=0",
        ],
    ),
    (
        "pm_kvq/utils/chatbot.py",
        [
            "reset_entropy_state(state)",
            "pm_kvq_entropy_forward_wrapped",
        ],
    ),
]


def main():
    failed = False
    for rel_path, markers in CHECKS:
        path = ROOT / rel_path
        if not path.exists():
            print(f"[MISS] {rel_path}")
            failed = True
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        missing = [marker for marker in markers if marker not in text]
        if missing:
            print(f"[FAIL] {rel_path}")
            for marker in missing:
                print(f"       missing: {marker}")
            failed = True
        else:
            print(f"[ OK ] {rel_path}")

    if failed:
        raise SystemExit("\nPM-KVQ importance-gated patch is incomplete on this machine.")

    print("\nPM-KVQ paper experiment patch looks complete.")


if __name__ == "__main__":
    main()
