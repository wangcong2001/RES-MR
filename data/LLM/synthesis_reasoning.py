
import csv
import json
import pandas as pd
import tiktoken
from tqdm import tqdm
from openai import OpenAI
import logging
import os
from datetime import datetime
import re
import ipdb
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from prompt.reasoning_prompts import build_reasoning_prompt_last

MAX_WORKERS = 20 

base_dir = ""
input_csv = base_dir + "data/V1/tmp/data4LLM_with_note.csv"
output_jsonl = base_dir + "data/V1/tmp/reasoning_trace.jsonl"
error_jsonl = base_dir + "data/V1/tmp/reasoning_error.jsonl"
log_file = os.path.join(base_dir, "log/model_api_reasoning_jsonl_last.log")


api_model = "xxx"
api_key = "xxx" 
base_url = "http://ip:port"

print(f'api_model:{api_model}, rul:{base_url}')

os.makedirs(os.path.dirname(log_file), exist_ok=True)
os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
os.makedirs(os.path.dirname(error_jsonl), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)

client = OpenAI(api_key=api_key, base_url=base_url)

file_write_lock = threading.Lock()

def safe_eval_list(x):
    if pd.isna(x): return []
    s = str(x).strip()
    if not s: return []
    try:
        value = eval(s)
        if isinstance(value, (list, tuple)): return list(value)
        return [value]
    except Exception:
        return []

def _format_name_field(raw):
    values = safe_eval_list(raw)
    cleaned = [str(v).strip() for v in values if str(v).strip()]
    return "; ".join(cleaned) or "None"

def _build_name_dicts(raw):
    result = []
    for item in safe_eval_list(raw):
        name = str(item).strip()
        if name: result.append({"name": name})
    return result

def summarize_prior_visits(history_rows):
    if history_rows is None or len(history_rows) == 0:
        return "No previous hospital visits were recorded."
    summaries = []
    for idx, (_, row) in enumerate(history_rows.iterrows(), 1):
        diag_text = _format_name_field(row.get("diagnose", "[]"))
        proc_text = _format_name_field(row.get("procedure", "[]"))
        drug_text = _format_name_field(row.get("drug_name", "[]"))
        hadm_value = row.get("HADM_ID", "")
        summaries.append(
            f"{idx}. HADM_ID={hadm_value} | "
            f"Diagnoses: {diag_text} | Procedures: {proc_text} | Drugs: {drug_text}"
        )
    return "\n".join(summaries)

def _safe_int(value):
    if pd.isna(value): return None
    try: return int(value)
    except Exception:
        try: return int(float(value))
        except Exception: return value

def _norm_name(name: str) -> str:
    if name is None: return ""
    s = str(name).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def _parse_name_list(raw: str):
    if raw is None: return []
    s = str(raw).strip()
    if not s: return []
    if s.startswith("[") and s.endswith("]"): s = s[1:-1].strip()
    if not s: return []
    parts = [p.strip().strip('"').strip("'") for p in s.split(",")]
    return [p for p in parts if p]

def parse_and_validate_reasoning(raw_output: str, diagnoses, label_drugs):
    reasoning_match = re.search(r"<reasoning>([\s\S]*?)</reasoning>", raw_output, re.IGNORECASE)
    answer_match = re.search(r"<answer>([\s\S]*?)</answer>", raw_output, re.IGNORECASE)
    if not reasoning_match or not answer_match:
        raise ValueError("Missing <reasoning> or <answer> block in model output.")

    reasoning_text = reasoning_match.group(1).strip()
    answer_text = answer_match.group(1).strip()

    diag_names = [
        str(d.get("name", "")).strip()
        for d in diagnoses
        if str(d.get("name", "")).strip()
    ]
    drug_names = [
        str(d.get("name", "")).strip()
        for d in label_drugs
        if str(d.get("name", "")).strip()
    ]

    if len(diag_names) == 0:
        pass
    if len(drug_names) == 0:
        pass

    diag_norm_to_name = {
        _norm_name(n): n for n in diag_names
    }

    drug_norm_to_name = {
        _norm_name(n): n for n in drug_names
    }

    step_pattern = re.compile(
        r"<step\s+([^>]*)>([\s\S]*?)</step>",
        re.IGNORECASE
    )
    steps = []
    used_diag_norms = set()
    current_drug_set = set() 

    for m in step_pattern.finditer(reasoning_text):
        attr_str = m.group(1)  
        body = m.group(2)

        step_index = None

        idx_match = re.search(r'index\s*=\s*"([^"]+)"', attr_str)
        if idx_match:
            try:
                step_index = int(idx_match.group(1))
            except ValueError:
                step_index = None
        else:
            bare_idx_match = re.match(r'\s*(\d+)\b', attr_str)
            if bare_idx_match:
                try:
                    step_index = int(bare_idx_match.group(1))
                except ValueError:
                    step_index = None

        diag_match = re.search(r'diag_name\s*=\s*"([^"]+)"', attr_str)
        if not diag_match:
            raise ValueError(f"Step missing diag_name attribute: {attr_str}")
        diag_name_raw = diag_match.group(1).strip()
        diag_norm = _norm_name(diag_name_raw)

        if diag_norm not in diag_norm_to_name:
            raise ValueError(f"Unknown diagnosis name in step: {diag_name_raw}")
        diag_name = diag_norm_to_name[diag_norm]

        think_match = re.search(r"<think>([\s\S]*?)</think>", body, re.IGNORECASE)
        if not think_match:
            raise ValueError(f"Step(index={step_index}, diag={diag_name}) missing <think> block.")
        think_text = think_match.group(1).strip()

        action_match = re.search(r"<action>([\s\S]*?)</action>", body, re.IGNORECASE)
        if not action_match:
            raise ValueError(f"Step(index={step_index}, diag={diag_name}) missing <action> block.")
        action_body = action_match.group(1)

        add_match = re.search(r"<ADD>([\s\S]*?)</ADD>", action_body, re.IGNORECASE)
        drop_match = re.search(r"<DROP>([\s\S]*?)</DROP>", action_body, re.IGNORECASE)
        keep_match = re.search(r"<KEEP>([\s\S]*?)</KEEP>", action_body, re.IGNORECASE)

        add_raw = add_match.group(1) if add_match else ""
        drop_raw = drop_match.group(1) if drop_match else ""
        keep_raw = keep_match.group(1) if keep_match else ""

        add_names_raw = _parse_name_list(add_raw)
        drop_names_raw = _parse_name_list(drop_raw)
        keep_flag = str(keep_raw).strip().upper() == "NO_CHANGE"

        num_nonempty = (len(add_names_raw) > 0) + (len(drop_names_raw) > 0) + (1 if keep_flag else 0)
        if num_nonempty != 1:
            raise ValueError(
                f"Step(index={step_index}, diag={diag_name}) "
                f"must have exactly one of ADD/DROP/KEEP non-empty."
            )

        def canon_list(name_list):
            result = []
            for nm in name_list:
                nrm = _norm_name(nm)
                if nrm not in drug_norm_to_name:
                    raise ValueError(
                        f"In step(index={step_index}, diag={diag_name}) "
                        f"found drug not in GOLD_LABEL_DRUGS: {nm}"
                    )
                result.append(drug_norm_to_name[nrm])
            return result

        add_canon = canon_list(add_names_raw)
        drop_canon = canon_list(drop_names_raw)

        if add_canon:
            dup = set(add_canon) & current_drug_set
            if dup:
                raise ValueError(
                    f"Step(index={step_index}, diag={diag_name}) "
                    f"tries to ADD drugs already in current set: {dup}"
                )
            current_drug_set.update(add_canon)
            action_type = "ADD"
            action_drugs = add_canon

        elif drop_canon:
            missing = set(drop_canon) - current_drug_set
            if missing:
                raise ValueError(
                    f"Step(index={step_index}, diag={diag_name}) "
                    f"tries to DROP drugs not in current set: {missing}"
                )
            current_drug_set.difference_update(drop_canon)
            action_type = "DROP"
            action_drugs = drop_canon

        else:
            action_type = "KEEP"
            action_drugs = []

        used_diag_norms.add(diag_norm)

        steps.append(
            {
                "index": step_index,
                "diag_name": diag_name,
                "diag_name_raw": diag_name_raw,
                "think": think_text,
                "action": {
                    "type": action_type,
                    "drugs": action_drugs,
                },
            }
        )

    expected_diag_norms = {_norm_name(n) for n in diag_names}
    missing_diag = expected_diag_norms - used_diag_norms
    extra_diag = used_diag_norms - expected_diag_norms
    if missing_diag or extra_diag:
        raise ValueError(
            f"Diagnosis coverage mismatch. Missing: {missing_diag}, Extra: {extra_diag}"
        )

    answer_names_raw = _parse_name_list(answer_text)
    answer_canon = []
    for nm in answer_names_raw:
        nrm = _norm_name(nm)
        if nrm not in drug_norm_to_name:
            raise ValueError(f"<answer> contains drug not in GOLD_LABEL_DRUGS: {nm}")
        answer_canon.append(drug_norm_to_name[nrm])

    final_set_from_steps = set(current_drug_set)
    final_set_from_answer = set(answer_canon)
    label_set = set(drug_names)

    if final_set_from_steps != label_set:
        raise ValueError(
            f"Final drug set from steps != GOLD_LABEL_DRUGS. "
            f"From steps: {final_set_from_steps}, Label: {label_set}"
        )

    if final_set_from_answer != label_set:
        raise ValueError(
            f"Final drug set in <answer> != GOLD_LABEL_DRUGS. "
            f"From answer: {final_set_from_answer}, Label: {label_set}"
        )

    return {
        "raw": raw_output,
        "steps": steps,
        "final_answer": answer_canon,
    }


def append_to_jsonl_safe(obj, file_path):
    with file_write_lock:  
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "a", encoding="utf-8") as f:
            line = json.dumps(obj, ensure_ascii=False)
            f.write(line + "\n")

def get_processed_ids_from_jsonl(file_path, id_key="HADM_ID"):
    if not os.path.exists(file_path):
        return set()
    processed = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                if id_key in obj:
                    processed.add(str(obj[id_key]))
            except Exception:
                continue
    return processed


def get_msg(prompt: str, max_retry: int = 3) -> str:
    last_err = None
    for i in range(max_retry):
        try:
            resp = client.chat.completions.create(
                model=api_model,
                messages=[
                    {"role": "system", "content": "You are a skilled clinician."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            return resp.choices[0].message.content
        except Exception as e:
            last_err = e
            import time
            time.sleep(1 + i) 
            
    raise RuntimeError(f"{max_retry}: {last_err}")


def process_single_subject(group_data):
    subject_id, group, skip_hadm_ids = group_data
    
    group_sorted = group.sort_values(["ADMITTIME_PARSED", "HADM_ID"])
    if group_sorted.empty:
        return None

    last_row = group_sorted.iloc[-1]
    hadm_id = last_row.get("HADM_ID")
    hadm_id_str = str(hadm_id)
    if hadm_id_str in skip_hadm_ids:
        return None

    history_rows = group_sorted.iloc[:-1]
    history_summary = summarize_prior_visits(history_rows)

    gender = last_row.get("GENDER", "")
    age = last_row.get("AGE", "")
    admit_time = last_row.get("ADMITTIME", "")
    hpi = last_row.get("history of present illness", "")
    pmh = last_row.get("past medical history", "")
    allergies = last_row.get("allergies", "")
    med_on_adm = last_row.get("med_on_adm", "")
    
    diagnoses = _build_name_dicts(last_row.get("diagnose", "[]"))
    procedures = _build_name_dicts(last_row.get("procedure", "[]"))
    label_drugs = _build_name_dicts(last_row.get("drug_name", "[]"))
    
    row_index = int(last_row.name)

    if len(diagnoses) == 0 or len(label_drugs) == 0:
        out_obj = {
            "index": row_index,
            "SUBJECT_ID": _safe_int(subject_id),
            "HADM_ID": _safe_int(hadm_id),
            "response": "",
            "note": "Skipped due to empty diagnosis or drugs"
        }
        append_to_jsonl_safe(out_obj, output_jsonl)
        return "skipped"

    try:
        prompt = build_reasoning_prompt_last(
            diagnoses=diagnoses,
            procedures=procedures,
            drugs=label_drugs,
            gender=str(gender),
            age=str(age),
            admit_time=str(admit_time),
            hpi=hpi,
            pmh=pmh,
            allergies=allergies,
            meds_on_adm_text=med_on_adm,
            initial_drug_names=[],
            label_drug_names=[d.get("name", "") for d in label_drugs],
            prior_visit_summary=history_summary,
        )

        raw_output = get_msg(prompt)

        parse_and_validate_reasoning(
            raw_output,
            diagnoses=diagnoses,
            label_drugs=label_drugs,
        )

        out_obj = {
            "index": row_index,
            "SUBJECT_ID": _safe_int(subject_id),
            "HADM_ID": _safe_int(hadm_id),
            "response": raw_output,
        }
        append_to_jsonl_safe(out_obj, output_jsonl)
        return "success"

    except Exception as e:
        logger.error(f"HADM_ID={hadm_id}, {e}")
        err_obj = {
            "index": row_index,
            "SUBJECT_ID": _safe_int(subject_id),
            "HADM_ID": _safe_int(hadm_id),
            "error": str(e),
            "raw_model_output": raw_output if "raw_output" in locals() else "",
        }
        append_to_jsonl_safe(err_obj, error_jsonl)
        return "error"

if __name__ == "__main__":
    df = pd.read_csv(input_csv)
    df["ADMITTIME_PARSED"] = pd.to_datetime(df.get("ADMITTIME"), errors="coerce")
    processed_success_ids = get_processed_ids_from_jsonl(output_jsonl, "HADM_ID")
    processed_error_ids = get_processed_ids_from_jsonl(error_jsonl, "HADM_ID")
    skip_hadm_ids = processed_success_ids 
    last_admissions = df.groupby("SUBJECT_ID", sort=False).tail(1).copy()
    last_admissions["HADM_ID_STR"] = last_admissions["HADM_ID"].astype(str)
    
    pending_subjects_set = set(
        last_admissions.loc[
            ~last_admissions["HADM_ID_STR"].isin(skip_hadm_ids),
            "SUBJECT_ID"
        ]
    )
    
    
    if not pending_subjects_set:
        exit()

    df_pending = df[df["SUBJECT_ID"].isin(pending_subjects_set)].copy()
    subject_groups = df_pending.groupby("SUBJECT_ID", sort=False)
    
    tasks = []
    for s_id, grp in subject_groups:
        tasks.append((s_id, grp, skip_hadm_ids))
        
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_single_subject, t): t[0] for t in tasks}
        
        for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing"):
            try:
                result = future.result()
            except Exception as exc:
                logger.error(f" {exc}")