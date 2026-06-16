import os
import json
import time
from tqdm import tqdm

import torch

from pm_kvq.utils.chatbot import chat
from pm_kvq.evaluation.eval_livecodebench.livecodebench import load_code_generation_dataset

DEFAULT_CODE_GENERATION_DATASET_PATH = "livecodebench/code_generation_lite"


def eval_livecodebench_code_generation(model, tokenizer, dataset_path=DEFAULT_CODE_GENERATION_DATASET_PATH, version="v6", n_responses=1, record=True, output_path=None, start=None, end=None, seed=42, resume=False, **kwargs):
    json_data = _load_existing_output(output_path) if resume else {}
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    dataset = load_code_generation_dataset(dataset_path, release_version=version)["test"]
    if start is not None and end is not None:
        dataset = dataset.select(range(start, end))

    for problem_id, sample in enumerate(tqdm(dataset)):
        for i in range(n_responses):
            record_key = f"{sample['question_id']}.{i}"
            if resume and _resume_record_matches(json_data.get(record_key), seed + i):
                continue

            torch.manual_seed(seed + i)
            prompt = f"### Question:\n{sample['question_content']}\n\n{sample['format_prompt']}" + "### Answer: (use the provided format with backticks)\n\n"
            input_len = len(tokenizer.encode(prompt))
            sample_start = time.time()
            response, total_length = chat(model, tokenizer, text=prompt, print_response=False, return_len=True, **kwargs)
            sample_elapsed = time.time() - sample_start
            if record:
                json_data[record_key] = {
                    "seed": seed + i,
                    "response": response,
                    "input_len": input_len,
                    "output_len": max(0, total_length - input_len),
                    "elapsed_sec": sample_elapsed,
                }
                _save_output(output_path, json_data)


def _load_existing_output(output_path):
    if not output_path or not os.path.exists(output_path):
        return {}
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_output(output_path, data):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    temporary_path = output_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    os.replace(temporary_path, output_path)


def _resume_record_matches(record, expected_seed):
    if not isinstance(record, dict):
        return False
    if str(record.get("response", "")).lstrip().startswith("Error:"):
        return False
    try:
        return int(record.get("seed")) == int(expected_seed)
    except (TypeError, ValueError):
        return False
