import re
import os
import json
import time
from tqdm import tqdm
import pandas as pd
import torch
from datasets import Dataset
from pm_kvq.utils.chatbot import chat

DEFAULT_DATASET_PATH = "datasets/aime/"

def eval_aime(model, tokenizer, dataset_path=DEFAULT_DATASET_PATH, version=2024, n_responses=1, record=True, output_path=None, start=None, end=None, seed=42, resume=False, **kwargs):
    json_data = _load_existing_output(output_path) if resume else {}
    problems, answers, ids = [], [], []
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    for subset in [f"aime_{version}_I", f"aime_{version}_II"]:
        for i in range(1, 16):
            pass
        # 加载题目和答案
        for i in range(1, 16):
            problem_file = os.path.join(dataset_path, subset, "problems", f"{i}.tex")
            if not os.path.exists(problem_file):
                continue
            with open(problem_file, "r") as f:
                problems.append(f.read())
                ids.append(f"{subset}.{i}")

        answer_file = os.path.join(dataset_path, subset, "answers.csv")
        if os.path.exists(answer_file):
            subset_answers = pd.read_csv(answer_file)["answer"].tolist()
            answers += [str(answer) for answer in subset_answers]
    
    if not problems:
        print(f"Error: No problems found in {dataset_path}")
        return 0.0

    dataset = Dataset.from_dict({"problem": problems, "answer": answers, "id": ids})
    if start is not None and end is not None:
        dataset = dataset.select(range(start, end))

    for problem_id, sample in enumerate(tqdm(dataset)):
        problem = sample["problem"]
        prompt = f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        input_ids = tokenizer.encode(prompt)
        
        # 预计算输入长度
        input_ids = tokenizer.encode(prompt)
        input_len = len(input_ids)

        for i in range(n_responses):
            record_key = f"{sample['id']}.{i}"
            if resume and _resume_record_matches(json_data.get(record_key), seed + i):
                continue

            torch.manual_seed(seed + i)
            # 调用整合后的 chat 函数
            sample_start = time.time()
            response, total_length = chat(model, tokenizer, text=prompt, print_response=False, return_len=True, **kwargs)
            sample_elapsed = time.time() - sample_start
            
            response_answer = math_postprocess(response)
            judgement = judge(response_answer, sample["answer"])
            
            if record:
                json_data[record_key] = {
                    "seed": seed + i,
                    "response": response,
                    "response_answer": response_answer,
                    "gold": sample["answer"],
                    "judgement": judgement,
                    "input_len": input_len,
                    "output_len": max(0, total_length - input_len),
                    "elapsed_sec": sample_elapsed,
                }
                _save_output(output_path, json_data)
                    
    acc = calculate_acc(output_path)
    return acc

def judge(str1, str2):
    if str1 is None and str2 is None: return True
    if str1 is None or str2 is None: return False
    try:
        ss1, ss2 = _strip_string(str1), _strip_string(str2)
        if ss1 == ss2: return True
        if normalize_final_answer(ss1) == normalize_final_answer(ss2): return True
    except:
        pass
    return str1 == str2

def calculate_acc(output_path):
    if not os.path.exists(output_path): return 0.0
    with open(output_path, "r") as f:
        json_data = json.load(f)
    if not json_data: return 0.0
    judgements = [json_data[key]["judgement"] for key in json_data]
    return sum(judgements) / len(judgements)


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


def math_postprocess(text: str) -> str:
    cand_ans = extract_boxed_answer(text, strip_double_curly_brace=True)
    if cand_ans: return cand_ans
    for maybe_ans in text.split("."):
        if re.search(r"final answer|answer is", maybe_ans.lower()):
            return normalize_final_answer(maybe_ans)
    return normalize_final_answer(text.split(".")[-1])

def extract_boxed_answer(pred_str, strip_double_curly_brace=False):
    boxed_str = last_boxed_only_string(pred_str)
    if not boxed_str: return None
    answer = remove_boxed(boxed_str)
    if answer and strip_double_curly_brace:
        match = re.match(r"^\{(.*)\}$", answer)
        if match: answer = match.group(1)
    return answer

def remove_boxed(s):
    left = "\\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left):-1]
    return None

def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0: return None
    i, num_left = idx, 0
    right_idx = None
    while i < len(string):
        if string[i] == "{": num_left += 1
        elif string[i] == "}":
            num_left -= 1
            if num_left == 0:
                right_idx = i
                break
        i += 1
    return string[idx:right_idx+1] if right_idx else None

def normalize_final_answer(final_answer: str) -> str:
    # 修复之前的截断点
    final_answer = str(final_answer).strip()
    SUB = [("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), (r"\ ", ""), (" ", ""), ("mbox", "text")]
    for b, a in SUB: 
        final_answer = final_answer.replace(b, a)
        
    REMS = ["square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours", "km", "units", "\\ldots", "points", "feet", "minutes", "digits", "degrees", "cm", "gm", "meters", "students", "\\text{s}", "\\text{.}", "\\text{}", r"^\circ", r"\;", r",\!", "{,}", '"', "\\dots", "\n", "\r"]
    for expr in REMS: 
        final_answer = final_answer.replace(expr, "")
        
    final_answer = re.sub(r"\\text\{.*?\}", lambda m: m.group(0)[6:-1], final_answer)
    final_answer = re.sub(r"\\(textbf|overline|boxed)\{(.*?)\}", r"\2", final_answer)
    
    if "is" in final_answer: 
        final_answer = final_answer.split("is")[-1]
        
    dollars = re.findall(r"\$(.*?)\$", final_answer)
    if dollars: 
        final_answer = dollars[-1]
        
    final_answer = final_answer.strip().replace("$", "")
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")
    return final_answer

def _fix_sqrt(string):
    return re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)

def _fix_fracs(string):
    return string.replace("tfrac", "frac").replace("dfrac", "frac")

def _fix_a_slash_b(string):
    parts = string.split("/")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"\\frac{{{parts[0]}}}{{{parts[1]}}}"
    return string

def _strip_string(string):
    string = str(string).strip().replace("\n", "").rstrip(".")
    string = string.replace("\\!", "").replace("\\ ", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    string = string.replace("\\cdot", "").replace("and", "").replace(" ", "")
    
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if string.startswith("."): 
        string = "0" + string
    
    if "j" in string and "i" not in string: 
        string = string.replace("j", "i")
    
    string = re.sub(r"(\d+)\.0+([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0+$", r"\1", string)
    
    string = _fix_sqrt(string)
    string = _fix_fracs(string)
    string = _fix_a_slash_b(string)
    return string
