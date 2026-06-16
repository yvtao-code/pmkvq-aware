import argparse
import glob
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path


BASELINE_LABEL = "pmkvq_time"
OURS_LABEL = "ours_importance"


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate paired PM-KVQ paper experiments across seeds.")
    parser.add_argument("--summary", action="append", default=[], help="Path to one compare *_summary.json file.")
    parser.add_argument("--glob", action="append", default=[], help="Glob for compare *_summary.json files.")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--markdown_path", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    summary_paths = collect_paths(args.summary, args.glob)
    if not summary_paths:
        raise SystemExit("No summary files found.")

    experiments = [load_experiment(path) for path in summary_paths]
    aggregate = build_aggregate(experiments)
    aggregate["source_summaries"] = summary_paths

    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    markdown_path = Path(args.markdown_path).expanduser().resolve() if args.markdown_path else output_path.with_suffix(".md")
    with open(markdown_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(aggregate))

    print_overview(aggregate)
    print("Saved aggregate JSON: {}".format(output_path))
    print("Saved aggregate Markdown: {}".format(markdown_path))


def collect_paths(explicit_paths, patterns):
    paths = []
    for path in explicit_paths:
        paths.append(str(Path(path).expanduser().resolve()))
    for pattern in patterns:
        paths.extend(str(Path(path).resolve()) for path in glob.glob(pattern, recursive=True))
    return sorted(dict.fromkeys(path for path in paths if os.path.isfile(path)))


def load_experiment(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    runs = {}
    for run in data.get("runs", []):
        label = run.get("label")
        if label:
            runs[label] = run
    return {"path": path, "runs": runs}


def build_aggregate(experiments):
    runs_by_label = defaultdict(list)
    for experiment in experiments:
        for label, run in experiment["runs"].items():
            runs_by_label[label].append(run)

    methods = {label: summarize_method(runs) for label, runs in sorted(runs_by_label.items())}
    paired = summarize_paired(experiments)
    return {
        "n_summary_files": len(experiments),
        "methods": methods,
        "paired_comparison": paired,
        "claim_guidance": {
            "supported": "At the same PM-KVQ per-layer budget upper bounds, the importance-aware schedule can improve Long-CoT accuracy.",
            "do_not_claim_from_this_experiment": [
                "lower actual memory",
                "faster inference",
                "uncertainty-gate benefit without an uncertainty ablation",
            ],
        },
    }


def summarize_method(runs):
    accuracy_values = []
    elapsed_values = []
    recorded_elapsed_values = []
    truncation_rates = []
    avg_output_lengths = []
    logical_last = []
    logical_peak = []
    logical_budget = []
    high_uncertainty_rates = []
    resumed_runs = 0
    total_correct = 0
    total_records = 0
    total_truncated = 0
    details = []

    for run in runs:
        report = run.get("output_report") or {}
        records = report.get("records") or []
        n_records = int(report.get("n_records", len(records)) or len(records))
        correct = sum(1 for record in records if bool(record.get("judgement", False)))
        if not records and run.get("accuracy") is not None:
            correct = int(round(float(run["accuracy"]) * n_records))
        accuracy = correct / n_records if n_records else run.get("accuracy")
        truncated = int(report.get("n_truncated", 0) or 0)

        total_correct += correct
        total_records += n_records
        total_truncated += truncated
        append_number(accuracy_values, accuracy)
        append_number(elapsed_values, comparable_elapsed(run))
        if report.get("timing_complete"):
            append_number(recorded_elapsed_values, report.get("total_recorded_elapsed_sec"))
        if n_records:
            truncation_rates.append(truncated / n_records)
        append_number(avg_output_lengths, report.get("avg_output_len"))

        logical = run.get("logical_kv") or {}
        partial_stats = bool(run.get("stats_partial_due_to_resume", False))
        if not partial_stats:
            append_number(logical_last, logical.get("total_logical_kv_last_mb"))
            append_number(logical_peak, logical.get("total_logical_kv_peak_mb"))
        append_number(logical_budget, logical.get("total_budget_mb"))
        state = logical.get("progressive_state") or {}
        entropy_updates = int(state.get("entropy_updates", 0) or 0)
        if entropy_updates and not partial_stats:
            high_uncertainty_rates.append(int(state.get("high_uncertainty_updates", 0) or 0) / entropy_updates)
        if int(run.get("resumed_from_records", 0) or 0) > 0:
            resumed_runs += 1

        details.append(
            {
                "seed": run.get("seed"),
                "accuracy": accuracy,
                "correct": correct,
                "n_records": n_records,
                "n_truncated": truncated,
                "elapsed_sec": run.get("elapsed_sec"),
                "total_recorded_elapsed_sec": report.get("total_recorded_elapsed_sec"),
                "logical_kv_last_mb": logical.get("total_logical_kv_last_mb"),
                "logical_kv_peak_mb": logical.get("total_logical_kv_peak_mb"),
                "budget_mb": logical.get("total_budget_mb"),
                "resumed_from_records": run.get("resumed_from_records", 0),
                "stats_partial_due_to_resume": bool(run.get("stats_partial_due_to_resume", False)),
            }
        )

    return {
        "n_runs": len(runs),
        "n_resumed_runs": resumed_runs,
        "total_correct": total_correct,
        "total_records": total_records,
        "pooled_accuracy": total_correct / total_records if total_records else None,
        "total_truncated": total_truncated,
        "accuracy_by_run": metric_stats(accuracy_values),
        "truncation_rate_by_run": metric_stats(truncation_rates),
        "avg_output_length_by_run": metric_stats(avg_output_lengths),
        "elapsed_sec_by_run": metric_stats(elapsed_values),
        "recorded_elapsed_sec_by_run": metric_stats(recorded_elapsed_values),
        "logical_kv_last_mb_by_run": metric_stats(logical_last),
        "logical_kv_peak_mb_by_run": metric_stats(logical_peak),
        "budget_mb_by_run": metric_stats(logical_budget),
        "high_uncertainty_rate_by_run": metric_stats(high_uncertainty_rates),
        "runs": details,
    }


def summarize_paired(experiments):
    totals = new_outcomes()
    by_question = defaultdict(new_outcomes)
    by_experiment = []
    accuracy_deltas = []
    elapsed_overhead_percents = []

    for experiment in experiments:
        baseline = experiment["runs"].get(BASELINE_LABEL)
        ours = experiment["runs"].get(OURS_LABEL)
        if baseline is None or ours is None:
            continue

        baseline_records = records_by_id(baseline)
        ours_records = records_by_id(ours)
        common_ids = sorted(set(baseline_records) & set(ours_records), key=question_sort_key)
        experiment_outcomes = new_outcomes()
        for question_id in common_ids:
            baseline_correct = bool(baseline_records[question_id].get("judgement", False))
            ours_correct = bool(ours_records[question_id].get("judgement", False))
            update_outcomes(totals, baseline_correct, ours_correct)
            update_outcomes(experiment_outcomes, baseline_correct, ours_correct)
            update_outcomes(by_question[question_id], baseline_correct, ours_correct)

        baseline_accuracy = accuracy_from_run(baseline)
        ours_accuracy = accuracy_from_run(ours)
        if baseline_accuracy is not None and ours_accuracy is not None:
            accuracy_deltas.append(ours_accuracy - baseline_accuracy)

        baseline_elapsed = comparable_elapsed(baseline)
        ours_elapsed = comparable_elapsed(ours)
        if baseline_elapsed and ours_elapsed is not None:
            elapsed_overhead_percents.append((ours_elapsed / baseline_elapsed - 1.0) * 100.0)

        by_experiment.append(
            {
                "source": experiment["path"],
                "seed": ours.get("seed", baseline.get("seed")),
                "baseline_accuracy": baseline_accuracy,
                "ours_accuracy": ours_accuracy,
                "accuracy_delta": None if baseline_accuracy is None or ours_accuracy is None else ours_accuracy - baseline_accuracy,
                "outcomes": finalize_outcomes(experiment_outcomes),
            }
        )

    finalized_totals = finalize_outcomes(totals)
    discordant = finalized_totals["ours_wins"] + finalized_totals["baseline_wins"]
    finalized_totals["exact_mcnemar_p_two_sided"] = exact_binomial_two_sided(
        finalized_totals["ours_wins"],
        finalized_totals["baseline_wins"],
    )
    finalized_totals["discordant_pairs"] = discordant

    return {
        "baseline_label": BASELINE_LABEL,
        "ours_label": OURS_LABEL,
        "n_paired_experiments": len(by_experiment),
        "pooled_outcomes": finalized_totals,
        "accuracy_delta_by_experiment": metric_stats(accuracy_deltas),
        "elapsed_overhead_percent_by_experiment": metric_stats(elapsed_overhead_percents),
        "experiments": by_experiment,
        "per_question": {
            question_id: finalize_outcomes(outcomes)
            for question_id, outcomes in sorted(by_question.items(), key=lambda item: question_sort_key(item[0]))
        },
    }


def records_by_id(run):
    records = (run.get("output_report") or {}).get("records") or []
    return {str(record.get("id")): record for record in records if record.get("id") is not None}


def accuracy_from_run(run):
    records = records_by_id(run)
    if records:
        return sum(1 for record in records.values() if bool(record.get("judgement", False))) / len(records)
    return to_float(run.get("accuracy"))


def comparable_elapsed(run):
    report = run.get("output_report") or {}
    if report.get("timing_complete"):
        return to_float(report.get("total_recorded_elapsed_sec"))
    if int(run.get("resumed_from_records", 0) or 0) > 0:
        return None
    return to_float(run.get("elapsed_sec"))


def new_outcomes():
    return {
        "both_correct": 0,
        "both_wrong": 0,
        "ours_wins": 0,
        "baseline_wins": 0,
        "n_pairs": 0,
    }


def update_outcomes(outcomes, baseline_correct, ours_correct):
    outcomes["n_pairs"] += 1
    if baseline_correct and ours_correct:
        outcomes["both_correct"] += 1
    elif not baseline_correct and not ours_correct:
        outcomes["both_wrong"] += 1
    elif ours_correct:
        outcomes["ours_wins"] += 1
    else:
        outcomes["baseline_wins"] += 1


def finalize_outcomes(outcomes):
    result = dict(outcomes)
    result["net_wins"] = result["ours_wins"] - result["baseline_wins"]
    return result


def exact_binomial_two_sided(successes, failures):
    n = int(successes) + int(failures)
    if n == 0:
        return None
    k = min(int(successes), int(failures))
    lower_tail = sum(combination(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * lower_tail)


def combination(n, k):
    k = min(int(k), int(n) - int(k))
    result = 1
    for i in range(1, k + 1):
        result = result * (int(n) - k + i) // i
    return result


def metric_stats(values):
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": statistics.mean(clean),
        "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
    }


def append_number(values, value):
    converted = to_float(value)
    if converted is not None:
        values.append(converted)


def to_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def question_sort_key(question_id):
    parts = str(question_id).replace(".", "_").split("_")
    numbers = [int(part) for part in parts if part.isdigit()]
    return (0, numbers, str(question_id)) if numbers else (1, [], str(question_id))


def render_markdown(aggregate):
    methods = aggregate["methods"]
    paired = aggregate["paired_comparison"]
    pooled = paired["pooled_outcomes"]
    lines = [
        "# PM-KVQ Paper Experiment Aggregate",
        "",
        "## Main Result",
        "",
        "- Paired records: {}".format(pooled["n_pairs"]),
        "- Ours wins / PM-KVQ wins: {} / {}".format(pooled["ours_wins"], pooled["baseline_wins"]),
        "- Net wins: {}".format(pooled["net_wins"]),
        "- Exact McNemar p-value: {}".format(fmt(pooled.get("exact_mcnemar_p_two_sided"), 6)),
        "- Mean accuracy delta across paired experiments: {}".format(
            fmt(paired["accuracy_delta_by_experiment"]["mean"], 4)
        ),
        "",
        "## Method Summary",
        "",
        "| Method | Runs | Pooled accuracy | Accuracy mean | Accuracy std | Truncated | Logical peak MB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in (BASELINE_LABEL, OURS_LABEL):
        method = methods.get(label)
        if method is None:
            continue
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                label,
                method["n_runs"],
                fmt(method["pooled_accuracy"], 4),
                fmt(method["accuracy_by_run"]["mean"], 4),
                fmt(method["accuracy_by_run"]["std"], 4),
                method["total_truncated"],
                fmt(method["logical_kv_peak_mb_by_run"]["mean"], 3),
            )
        )

    lines.extend(
        [
            "",
            "## Paired Experiments",
            "",
            "| Seed | PM-KVQ accuracy | Ours accuracy | Delta | Ours wins | PM-KVQ wins |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for experiment in paired["experiments"]:
        outcomes = experiment["outcomes"]
        lines.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                experiment.get("seed"),
                fmt(experiment.get("baseline_accuracy"), 4),
                fmt(experiment.get("ours_accuracy"), 4),
                fmt(experiment.get("accuracy_delta"), 4),
                outcomes["ours_wins"],
                outcomes["baseline_wins"],
            )
        )

    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- Supported: {}".format(aggregate["claim_guidance"]["supported"]),
            "- Do not claim lower actual memory or faster inference from this experiment.",
            "- Treat uncertainty gating as an ablation target until it shows a measurable contribution.",
            "",
        ]
    )
    return "\n".join(lines)


def print_overview(aggregate):
    print("\n== Aggregate overview ==")
    for label, method in aggregate["methods"].items():
        print(
            "{}: pooled_acc={} correct={}/{} runs={}".format(
                label,
                fmt(method["pooled_accuracy"], 4),
                method["total_correct"],
                method["total_records"],
                method["n_runs"],
            )
        )
    outcomes = aggregate["paired_comparison"]["pooled_outcomes"]
    print(
        "paired: ours_wins={} baseline_wins={} net={} p={}".format(
            outcomes["ours_wins"],
            outcomes["baseline_wins"],
            outcomes["net_wins"],
            fmt(outcomes.get("exact_mcnemar_p_two_sided"), 6),
        )
    )


def fmt(value, digits):
    if value is None:
        return "NA"
    return ("{:.%df}" % digits).format(float(value))


if __name__ == "__main__":
    main()
