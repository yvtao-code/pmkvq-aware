import argparse
import json
import os


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", required=True)
    parser.add_argument("inputs", nargs="+")
    return parser.parse_args()


def main():
    args = parse_args()
    merged = {}
    for path in args.inputs:
        with open(path, "r") as f:
            data = json.load(f)
        for key, item in data.items():
            canonical_key = key.replace(".error", ".0")
            if canonical_key not in merged or should_replace(merged[canonical_key], item):
                merged[canonical_key] = item

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(dict(sorted(merged.items())), f, indent=4)

    print_summary(merged, args.output_path)


def should_replace(old_item, new_item):
    old_is_error = "error" in old_item
    new_is_error = "error" in new_item
    if old_is_error and not new_is_error:
        return True
    if not old_is_error and new_is_error:
        return False
    return True


def print_summary(data, output_path):
    n_records = len(data)
    n_errors = sum(1 for item in data.values() if "error" in item)
    n_correct = sum(1 for item in data.values() if bool(item.get("judgement", False)))
    n_truncated = sum(1 for item in data.values() if int(item.get("output_len", 0) or 0) >= 8192)
    accuracy = n_correct / n_records if n_records else 0.0
    print("saved:", output_path)
    print("records:", n_records)
    print("accuracy:", accuracy)
    print("errors:", n_errors)
    print("truncated_at_8192:", n_truncated)
    for key, item in sorted(data.items()):
        print(
            "{} ok={} out={} answer={} gold={}".format(
                key,
                bool(item.get("judgement", False)),
                item.get("output_len", 0),
                item.get("response_answer"),
                item.get("gold"),
            )
        )


if __name__ == "__main__":
    main()
