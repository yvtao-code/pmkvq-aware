import argparse
import json
import os
from collections import OrderedDict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="append", default=[], help="Path to a smoke *_summary.json file.")
    parser.add_argument(
        "--output",
        action="append",
        default=[],
        help="Raw eval output as LABEL=PATH. If LABEL is omitted, the file stem is used.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--tail_chars", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    runs = OrderedDict()

    for summary_path in args.summary:
        for label, run in load_summary_runs(summary_path):
            runs[unique_label(runs, label)] = run

    for output_arg in args.output:
        label, output_path = parse_labeled_path(output_arg)
        run = load_raw_output_run(label, output_path, args.max_new_tokens, args.tail_chars)
        runs[unique_label(runs, label)] = run

    if not runs:
        raise SystemExit("No runs loaded. Pass --summary or --output.")

    print_run_overview(runs)
    print_question_table(runs)
    print_wrong_cases(runs)


def load_summary_runs(summary_path):
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stem = os.path.splitext(os.path.basename(summary_path))[0]
    results = []
    for run in data.get("runs", []):
        label = str(run.get("label") or stem)
        if len(data.get("runs", [])) > 1:
            label = "{}:{}".format(stem, label)
        records = run.get("output_report", {}).get("records", [])
        results.append(
            (
                label,
                {
                    "source": summary_path,
                    "label": label,
                    "accuracy": run.get("accuracy"),
                    "records": normalize_records(records, run.get("output_report", {}).get("max_output_len")),
                    "meta": summarize_meta(run),
                },
            )
        )
    return results


def load_raw_output_run(label, output_path, max_new_tokens, tail_chars):
    with open(output_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = []
    for key, item in data.items():
        output_len = int(item.get("output_len", 0) or 0)
        response = str(item.get("response", "") or "")
        record = {
            "id": key,
            "judgement": bool(item.get("judgement", False)),
            "gold": item.get("gold"),
            "response_answer": item.get("response_answer"),
            "input_len": item.get("input_len"),
            "output_len": output_len,
            "truncated": output_len >= int(max_new_tokens),
        }
        if tail_chars > 0 and response:
            record["response_tail"] = response[-tail_chars:]
        records.append(record)

    accuracy = sum(1 for record in records if record["judgement"]) / len(records) if records else None
    return {
        "source": output_path,
        "label": label,
        "accuracy": accuracy,
        "records": normalize_records(records, max_new_tokens),
        "meta": {},
    }


def normalize_records(records, max_output_len):
    normalized = OrderedDict()
    for record in records:
        item = dict(record)
        item["id"] = str(item.get("id"))
        item["judgement"] = bool(item.get("judgement", False))
        item["output_len"] = int(item.get("output_len", 0) or 0)
        if "truncated" not in item:
            item["truncated"] = bool(max_output_len is not None and item["output_len"] >= int(max_output_len))
        item["status"] = classify_record(item)
        normalized[item["id"]] = item
    return normalized


def classify_record(record):
    if record.get("judgement", False):
        return "correct_truncated" if record.get("truncated", False) else "correct"
    if record.get("truncated", False):
        return "wrong_truncated"
    answer = str(record.get("response_answer") or "").strip()
    if not answer:
        return "wrong_no_answer"
    return "wrong_nontruncated"


def summarize_meta(run):
    meta = {}
    for key in (
        "progressive_policy",
        "budget_scale",
        "generated_protection_mode",
        "generated_protection_scope",
        "generated_protection_prefix_blocks",
        "generated_protection_keep_ratio",
        "generated_protection_max_blocks",
    ):
        if key in run:
            meta[key] = run.get(key)

    logical = run.get("logical_kv") or {}
    for key in ("total_logical_kv_last_mb", "total_logical_kv_peak_mb", "total_budget_mb"):
        if key in logical:
            meta[key] = logical.get(key)
    return meta


def print_run_overview(runs):
    print("\n== Run overview ==")
    print(format_row(["label", "acc", "correct", "trunc", "wrong_nontrunc", "avg_len", "scope", "last_mb"], [34, 8, 9, 7, 15, 9, 8, 9]))
    for label, run in runs.items():
        records = list(run["records"].values())
        n = len(records)
        correct = sum(1 for record in records if record["judgement"])
        truncated = sum(1 for record in records if record.get("truncated", False))
        wrong_nontrunc = sum(1 for record in records if record["status"] == "wrong_nontruncated")
        avg_len = sum(record["output_len"] for record in records) / n if n else 0.0
        meta = run.get("meta", {})
        print(
            format_row(
                [
                    label,
                    fmt_float(run.get("accuracy")),
                    "{}/{}".format(correct, n),
                    str(truncated),
                    str(wrong_nontrunc),
                    "{:.1f}".format(avg_len),
                    str(meta.get("generated_protection_scope", "")),
                    fmt_float(meta.get("total_logical_kv_last_mb")),
                ],
                [34, 8, 9, 7, 15, 9, 8, 9],
            )
        )


def print_question_table(runs):
    print("\n== Per-question comparison ==")
    all_ids = sorted({key for run in runs.values() for key in run["records"].keys()}, key=question_sort_key)
    widths = [18, 8] + [24 for _ in runs]
    print(format_row(["id", "gold"] + list(runs.keys()), widths))
    for qid in all_ids:
        gold = first_value(runs, qid, "gold")
        cells = [qid, str(gold)]
        for run in runs.values():
            record = run["records"].get(qid)
            cells.append(short_record(record))
        print(format_row(cells, widths))


def print_wrong_cases(runs):
    print("\n== Wrong cases ==")
    for label, run in runs.items():
        wrong = [record for record in run["records"].values() if not record["judgement"]]
        if not wrong:
            print("\n[{}] no wrong cases".format(label))
            continue

        print("\n[{}]".format(label))
        print(format_row(["id", "status", "gold", "answer", "len"], [18, 20, 8, 38, 8]))
        for record in wrong:
            print(
                format_row(
                    [
                        record["id"],
                        record["status"],
                        str(record.get("gold")),
                        compact(record.get("response_answer"), 36),
                        str(record.get("output_len", 0)),
                    ],
                    [18, 20, 8, 38, 8],
                )
            )
            if record.get("response_tail"):
                print("  tail: {}".format(compact(record["response_tail"].replace("\n", " "), 220)))


def short_record(record):
    if record is None:
        return "missing"
    status = record["status"]
    if status == "correct":
        prefix = "OK"
    elif status == "correct_truncated":
        prefix = "OK_T"
    elif status == "wrong_truncated":
        prefix = "T"
    elif status == "wrong_no_answer":
        prefix = "NOANS"
    else:
        prefix = "W"
    return "{} ans={} len={}".format(prefix, compact(record.get("response_answer"), 8), record.get("output_len", 0))


def parse_labeled_path(value):
    if "=" in value:
        label, path = value.split("=", 1)
        return label.strip(), path.strip()
    path = value.strip()
    return os.path.splitext(os.path.basename(path))[0], path


def unique_label(existing, label):
    if label not in existing:
        return label
    i = 2
    while "{}#{}".format(label, i) in existing:
        i += 1
    return "{}#{}".format(label, i)


def first_value(runs, qid, key):
    for run in runs.values():
        record = run["records"].get(qid)
        if record is not None and record.get(key) is not None:
            return record.get(key)
    return ""


def question_sort_key(qid):
    parts = str(qid).replace(".", "_").split("_")
    nums = []
    for part in parts:
        if part.isdigit():
            nums.append(int(part))
    return nums or [str(qid)]


def format_row(values, widths):
    cells = []
    for value, width in zip(values, widths):
        text = compact(value, width - 1)
        cells.append(text.ljust(width))
    return " ".join(cells).rstrip()


def compact(value, limit):
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)] + "..."


def fmt_float(value):
    if value is None:
        return ""
    try:
        return "{:.3f}".format(float(value))
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
