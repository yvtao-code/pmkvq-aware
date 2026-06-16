import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the fixed PM-KVQ vs importance-aware paper configuration across seeds."
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rep_scales", required=True)
    parser.add_argument("--kv_budgets", required=True)
    parser.add_argument("--experiment_name", default="aime2024_final_prefix_scale085_30q_8192")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds. Split this list across servers.")
    parser.add_argument("--benchmark", default="aime", choices=["aime", "cmimc", "livecodebench"])
    parser.add_argument("--version", default="2024")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=30)
    parser.add_argument("--n_responses", type=int, default=1)
    parser.add_argument("--backend", default="fake", choices=["fake", "real"])
    parser.add_argument("--budget_scale", type=float, default=0.085)
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--no_sample", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--no_force_eager_attention", action="store_true")
    parser.set_defaults(resume=True)
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    commands = []
    summaries = []
    for seed in seeds:
        output_path = output_dir / "{}_seed{}.json".format(args.experiment_name, seed)
        command = build_command(args, seed, output_path)
        commands.append(command)
        summaries.append(str(output_path.with_name(output_path.stem + "_summary.json")))

    manifest = {
        "experiment_name": args.experiment_name,
        "paper_configuration": paper_configuration(),
        "arguments": vars(args),
        "summary_paths": summaries,
        "commands": [command_for_display(command) for command in commands],
    }
    manifest_path = output_dir / "{}_manifest.json".format(args.experiment_name)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Paper configuration:")
    for key, value in paper_configuration().items():
        print("  {}={}".format(key, value))
    print("Manifest: {}".format(manifest_path))

    failures = []
    for seed, command in zip(seeds, commands):
        print("\n=== seed {} ===".format(seed))
        print(command_for_display(command))
        if args.dry_run:
            continue

        completed = subprocess.run(command, cwd=str(ROOT), env=python_env(), check=False)
        if completed.returncode != 0:
            failures.append({"seed": seed, "returncode": completed.returncode})
            if not args.continue_on_error:
                break

    if failures:
        raise SystemExit("Paper suite failed: {}".format(failures))

    print("\nCompleted seeds: {}".format(",".join(str(seed) for seed in seeds)))
    print("Collect all *_summary.json files, then run scripts/aggregate_pmkvq_paper_results.py.")


def parse_seeds(value):
    seeds = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        seed = int(item)
        if seed not in seeds:
            seeds.append(seed)
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer.")
    return seeds


def paper_configuration():
    return {
        "comparison": "same PM-KVQ rep_scales and scaled per-layer kv_budgets",
        "ours_policy": "importance",
        "generated_protection_mode": "soft",
        "generated_protection_scope": "prefix",
        "importance_block_size": 32,
        "protected_prompt_tokens": -1,
        "protected_generated_candidate_tokens": 256,
        "generated_protection_keep_ratio": 0.25,
        "generated_protection_min_k_bits": 8,
        "generated_protection_min_v_bits": 8,
        "ours_min_k_bits": 4,
        "ours_min_v_bits": 4,
        "ours_max_kv_bit_gap": 1,
        "baseline_min_k_bits": 2,
        "baseline_min_v_bits": 2,
    }


def build_command(args, seed, output_path):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "smoke_pmkvq_compare.py"),
        "--model_path",
        args.model_path,
        "--output_path",
        str(output_path),
        "--benchmark",
        args.benchmark,
        "--version",
        str(args.version),
        "--seed",
        str(seed),
        "--start",
        str(args.start),
        "--end",
        str(args.end),
        "--n_responses",
        str(args.n_responses),
        "--backend",
        args.backend,
        "--rep_scales",
        args.rep_scales,
        "--kv_budgets",
        args.kv_budgets,
        "--budget_scale",
        str(args.budget_scale),
        "--n_sink_token",
        "1",
        "--n_sink_token_bits",
        "16",
        "--n_window_token",
        "128",
        "--n_window_token_bits",
        "16",
        "--n_init_kv_bits",
        "16",
        "--generated_protection_mode",
        "soft",
        "--generated_protection_scope",
        "prefix",
        "--generated_protection_keep_ratio",
        "0.25",
        "--importance_block_size",
        "32",
        "--ours_protected_prompt_tokens",
        "-1",
        "--ours_protected_generated_tokens",
        "256",
        "--generated_protection_min_k_bits",
        "8",
        "--generated_protection_min_v_bits",
        "8",
        "--ours_min_k_bits",
        "4",
        "--ours_min_v_bits",
        "4",
        "--ours_max_kv_bit_gap",
        "1",
        "--baseline_min_k_bits",
        "2",
        "--baseline_min_v_bits",
        "2",
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--torch_dtype",
        args.torch_dtype,
    ]
    if args.resume:
        command.append("--resume")
    if args.no_sample:
        command.append("--no_sample")
    if args.trust_remote_code:
        command.append("--trust_remote_code")
    if args.no_force_eager_attention:
        command.append("--no_force_eager_attention")
    return command


def python_env():
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT) if not existing else str(ROOT) + os.pathsep + existing
    return env


def command_for_display(command):
    return " ".join(shlex.quote(str(part)) for part in command)


if __name__ == "__main__":
    main()
