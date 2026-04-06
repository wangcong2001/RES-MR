import json
import os
import numpy as np
from transformers import AutoTokenizer
from tqdm import tqdm

# ================= 配置区域 =================
MODEL_NAME = "MODEL_PATH"
DATASET_PATH = "DATAPATH/data_all.jsonl"

output_sft_path = "DATAPATH/sft_training_data_all.jsonl"
output_sft_train_path = "DATAPATH/sft_training_data_train.jsonl"
output_sft_val_path = "DATAPATH/sft_training_data_val.jsonl"
output_sft_test_path = "DATAPATH/sft_training_data_test.jsonl"

MAX_KEEP_LEN = 8192

def load_txt(path: str):
    meds = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            med = line.strip()
            if med:
                meds.append(med)
    return meds

def format_prompt_prefix(instruction, input_text):
    return f"""### Instruction:
{instruction}
### Input:
{input_text}
### Response:
"""

def format_response_suffix(output_text):
    return f"""{output_text}<|end_of_text|>"""

def format_full(instruction, input_text, output_text):
    return format_prompt_prefix(instruction, input_text) + format_response_suffix(output_text)

def token_len(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))

def print_stats(arr, title):
    arr = np.array(arr)
    print("="*40)

def main():
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception as e:
        tokenizer = AutoTokenizer.from_pretrained("MODEL_PATH", use_fast=False)
    data = []
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    full_lens_all = []
    prompt_lens_all = []
    resp_lens_all = []
    full_lens_kept = []
    prompt_lens_kept = []
    resp_lens_kept = []
    filtered_data = []
    drop_cnt = 0
    drop_indices = []
    longest_sample_idx = -1
    max_full_len = 0
    for idx, item in tqdm(enumerate(data), total=len(data)):
        curr_medications = item.get("target", [])
        curr_demographics = item.get("curr_demographics", "")
        history_text = item.get("history_text", "")
        curr_note = item.get("curr_note", "")
        curr_diagnosis = item.get("curr_diagnosis", "")
        curr_procedures = item.get("curr_procedures", "")
        rag_context_text = item.get("rag_context_text", "")
        history_drugs = item.get("history_drugs", "")
        rag_pos = item.get("rag_pos", [])
        candidate_drugs = list(set(rag_pos))
        candidate_drugs = list(set(candidate_drugs))
        np.random.shuffle(candidate_drugs)
        candidate_drugs = candidate_drugs
        instruction = (
            "You are an expert clinical reasoning assistant. Your task is to recommend a medication prescription "
            "based on the patient's history, previous medication usage, and current clinical detail.\n\n"
            "You MUST generate a step-by-step reasoning trace following this strict XML format:\n"
            "1. <reasoning>: Wrap the entire reasoning process inside this tag.\n"
            "2. Within <reasoning>, create ONE <step> for EACH diagnosis listed in the [Current Admission] section.\n"
            "   - <think>: Analyze the specific diagnosis using patient context (HPI, PMH, History). "
            "CRITICAL: You MUST check [Medication History] to see if the patient was previously on relevant drugs. "
            "Decide whether to resume or stop them based on the current situation.\n"
            "   - <action>: Output the prescription changes for this step using <ADD>, <DROP>, or <KEEP> tags.\n"
            "3. <answer>: After all steps, output the final list of recommended drugs inside this tag.\n\n"
            "Do not output any text outside the XML tags. Ensure the reasoning is clinically sound and the final list is accurate."
        )
        input_text = f"""
[Patient Demographics]
{curr_demographics}
[Medical History (Previous Visits)]
{history_text}
[Current Admission Clinical Details]
Clinical Note Fragment: {curr_note}
[Medication History (Past Prescriptions)]
The following drugs represent the patient's established medication regimen.
{history_drugs}
[Retrieved Medical Knowledge]
{candidate_drugs}
[Current Diagnoses & Procedures]
Diagnoses: {curr_diagnosis}
Procedures: {curr_procedures}
Based on the above information, provide the reasoning trace and the final prescription list.
"""
        output_text = item.get("output", "")
        item["instruction"] = instruction
        item["input"] = input_text

        prompt_text = format_prompt_prefix(instruction, input_text)
        resp_text = format_response_suffix(output_text)
        full_text = prompt_text + resp_text
        prompt_len = token_len(tokenizer, prompt_text)
        resp_len = token_len(tokenizer, resp_text)
        if prompt_len > 4096:
            drop_cnt += 1
            drop_indices.append(idx)
            continue
        if resp_len > 4096:
            drop_cnt += 1
            drop_indices.append(idx)
            continue
        full_len = prompt_len + resp_len
        prompt_lens_all.append(prompt_len)
        resp_lens_all.append(resp_len)
        full_lens_all.append(full_len)
        if full_len > max_full_len:
            max_full_len = full_len
            longest_sample_idx = idx
        if full_len > MAX_KEEP_LEN:
            drop_cnt += 1
            drop_indices.append(idx)
            continue
        filtered_data.append(item)
        prompt_lens_kept.append(prompt_len)
        resp_lens_kept.append(resp_len)
        full_lens_kept.append(full_len)
    split_point = int(len(filtered_data) * 2 / 3)
    data_train = filtered_data[:split_point]
    eval_len = int(len(filtered_data[split_point:]) / 2)
    data_test = filtered_data[split_point : split_point + eval_len]
    data_eval = filtered_data[split_point + eval_len :]
    def save_jsonl(data, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    save_jsonl(filtered_data, output_sft_path)
    save_jsonl(data_train, output_sft_train_path)
    save_jsonl(data_eval, output_sft_val_path)
    save_jsonl(data_test, output_sft_test_path)
if __name__ == "__main__":
    main()
