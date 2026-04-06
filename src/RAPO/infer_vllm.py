import os
import re
import json
import ast
import argparse
import random
import torch
from typing import List, Dict, Any, Optional, Set, Tuple

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            rows.append(json.loads(line))
    return rows

def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
REASONING_RE = re.compile(r"<reasoning>\s*(.*?)\s*</reasoning>", re.DOTALL | re.IGNORECASE)
STEP_RE = re.compile(r"<step\b[^>]*diag_name\s*=\s*\"(.*?)\"[^>]*>(.*?)</step>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.DOTALL | re.IGNORECASE)

def extract_answer_meds(xml_text: str) -> List[str]:
    m = ANSWER_RE.search(xml_text)
    if not m: return []
    body = m.group(1).strip()
    lb = body.find("[")
    rb = body.find("]")
    if lb == -1 or rb == -1 or rb < lb: return []
    inside = body[lb + 1 : rb].strip()
    if not inside: return []
    parts = [p.strip() for p in inside.split(",")]
    meds = []
    for p in parts:
        p = p.strip().strip("'").strip('"')
        if p: meds.append(p)
    return list(dict.fromkeys(meds)) 

def parse_target_field(target_val: Any) -> List[str]:
    if target_val is None: return []
    if isinstance(target_val, list): return [str(x) for x in target_val]
    if isinstance(target_val, str):
        s = target_val.strip()
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list): return [str(x) for x in v]
        except: pass
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1]
            return [p.strip().strip("'").strip('"') for p in inner.split(",") if p.strip()]
    return [str(target_val)]

def _extract_tag_text(block: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", block, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""

def _parse_bracket_list(text: str) -> List[str]:
    if not text or "NO_CHANGE" in text: return []
    lb = text.find("[")
    rb = text.find("]")
    if lb == -1 or rb == -1: return []
    inside = text[lb + 1 : rb].strip()
    if not inside: return []
    return list(set([p.strip().strip("'").strip('"') for p in inside.split(",") if p.strip()]))

def parse_pred_xml_to_json(xml_text: str) -> Dict[str, Any]:
    steps_out = []
    m_reason = REASONING_RE.search(xml_text)
    reasoning_body = m_reason.group(1) if m_reason else xml_text
    
    for m in STEP_RE.finditer(reasoning_body):
        diag_name = (m.group(1) or "").strip()
        step_body = m.group(2) or ""
        
        action_block = ""
        m_action = ACTION_RE.search(step_body)
        if m_action: action_block = m_action.group(1)
        
        steps_out.append({
            "diag_name": diag_name,
            "think": _extract_tag_text(step_body, "think"),
            "action": {
                "add": _parse_bracket_list(_extract_tag_text(action_block, "ADD")),
                "drop": _parse_bracket_list(_extract_tag_text(action_block, "DROP")),
                "keep": _parse_bracket_list(_extract_tag_text(action_block, "KEEP")),
            }
        })
    return {"steps": steps_out, "answer": extract_answer_meds(xml_text)}

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)

    data = read_jsonl(args.data_path)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    
    prompts = []
    for ex in data:
        instruction = ex.get("instruction", "")
        user_input = ex.get("input", "")
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user_input},
        ]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt_str)

    llm = LLM(
        model=args.base_model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        disable_log_stats=False,
        enable_lora=bool(args.adapter_path),
    )
    lora_req = None
    if args.adapter_path:
        lora_req = LoRARequest("adapter", 1, args.adapter_path)

    sampling_params = SamplingParams(
        temperature=0.0,  
        top_p=1.0,
        max_tokens=args.max_new_tokens,
        stop=["</answer>", "<|eot_id|>", "<|end_of_text|>"], 
        include_stop_str_in_output=True
    )

    outputs = llm.generate(
        prompts, 
        sampling_params, 
        lora_request=lora_req,
        use_tqdm=True
    )
    out_rows = []
    for i, out in enumerate(outputs):
        ex = data[i]
        gen_text = out.outputs[0].text.strip()
        parsed = parse_pred_xml_to_json(gen_text)
        pred_meds = parsed["answer"]
        target_meds = parse_target_field(ex.get("target"))
        out_rows.append({
            "subject_id": ex.get("subject_id"),
            "hadm_id": ex.get("hadm_id"),
            "pred_xml": gen_text,
            "pred_json": parsed,
            "pred_meds": pred_meds,
            "target_meds": target_meds,
        })

    write_jsonl(args.output_path, out_rows)

if __name__ == "__main__":
    main()