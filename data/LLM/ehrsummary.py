# %%
import csv
import ipdb
import pandas as pd
import tiktoken
from tqdm import tqdm, trange
from openai import OpenAI
import logging
import os
from datetime import datetime
import re

base_dir = ""
log_file = os.path.join(base_dir, "log/model_api.log")
if not os.path.exists(log_file):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)


api_model = "MODEL_NAME"  

client = OpenAI(
    api_key="EMPTY",         
    base_url="http://ip:port/v1" 
)


encoding = tiktoken.get_encoding("MODEL_NAME")


def append_to_csv(data_dict, file_path, fieldnames):
    file_exists = os.path.exists(file_path)
    
    with open(file_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        if isinstance(data_dict, dict):
            data_dict = [data_dict]
        writer.writerows(data_dict)


def get_processed_ids(file_path, id_col="HADM_ID"):
    if not os.path.exists(file_path):
        return set()
    try:
        df = pd.read_csv(file_path, usecols=[id_col])
        return set(df[id_col].unique())
    except Exception:
        return set()


def regex_rescue(text: str) -> str:
    text_upper = text.upper()
    target_sections = [
        "HISTORY OF PRESENT ILLNESS",
        "PAST MEDICAL HISTORY",
        "ALLERGIES",
        "MEDICATIONS ON ADMISSION",
        "DISCHARGE MEDICATIONS"
    ]
    
    stop_words = target_sections + [
        'Admission Date', 'Discharge Date', 'Date of Birth', 'Attending Physician', 'Chief Complaint', 'Social History', 'Family History', 'Physical Exam', 'Discharge labs', 'Discharge Diagnosis'
    ]
    extracted_content = {}
    
    for section in target_sections:
        pattern = re.escape(section) + r"[:\n\s]" 
        match = re.search(pattern, text, re.IGNORECASE)
        
        if match:
            start_idx = match.end()
            min_end_idx = len(text)
            
            for stop_word in stop_words:
                next_header_idx = text_upper.find(stop_word, start_idx)
                if next_header_idx != -1 and next_header_idx < min_end_idx:
                    min_end_idx = next_header_idx
            content = text[start_idx:min_end_idx].strip()
            content = content.lstrip(":").lstrip("-").strip()
            extracted_content[section] = content
        else:
            extracted_content[section] = "None listed."

    rescued_text = ""
    for section in target_sections:
        rescued_text += f"{section}:\n{extracted_content[section]}\n\n"
        
    return rescued_text


def generate_note_for_row(row, max_retry=3):
    subject_id = row["SUBJECT_ID"]
    hadm_id = row["HADM_ID"]
    note_text = str(row["notes_discharge_summary"])
    if len(encoding.encode(note_text)) < 16000: 
        origin_text_list = [note_text] 
    else:
        origin_text_list = devide_list_smart([note_text], chunk_size=14000, chunk_overlap=1000)

    valid_notes = []
    bad_records = []

    for part_idx, text in enumerate(origin_text_list):
        success = False
        last_output = ""
        for _ in range(max_retry):
            try:
                out = simplify_note(text)
                last_output = out
                if check_note(out):
                    valid_notes.append(out)
                    success = True
                    break
            except Exception as e:
                last_output = f"ERROR: {e}"
                continue

        if not success:
            try:
                rescued_input = regex_rescue(text)
                retry_out = simplify_note(rescued_input)
                
                if check_note(retry_out):
                    valid_notes.append(retry_out)
                    success = True
                else:
                    last_output = "Regex Rescue Failed Output:\n" + retry_out
                    
            except Exception as e:
                last_output = f"Regex Rescue Error: {e}"

        if not success:
            bad_records.append(
                {
                    "SUBJECT_ID": subject_id,
                    "HADM_ID": hadm_id,
                    "PART_INDEX": part_idx,
                    "RAW_TEXT": text, 
                    "MODEL_OUTPUT": last_output,
                }
            )

    return subject_id, hadm_id, valid_notes, bad_records

def call_api(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=api_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return resp.choices[0].message.content


def get_msg(prompt: str, max_retry: int = 3) -> str:
    last_err = None
    for attempt in range(max_retry):
        try:
            res = call_api(prompt)
            return res
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"{max_retry}: {last_err}")


def simplify_note(note: str) -> str:
    prompt = (
        "This is a extraction task."
        "Please summarize specific sections from a patient's discharge summary: "
        "1. HISTORY OF PRESENT ILLNESS, 2. PAST MEDICAL HISTORY, 3. ALLERGIES, "
        "4. MEDICATIONS ON ADMISSION 5.DISCHARGE MEDICATIONS. Ignore other details while in hospital and focus only on these sections.\n"
        "output template:\n"
        "HISTORY OF PRESENT ILLNESS:\n"
        "(Language summary as short as possible)\n"
        "PAST MEDICAL HISTORY:\n"
        "(Language summary as short as possible)\n"
        "ALLERGIES:\n"
        "(A series of allergies names, separated by commas, does not require any other information)\n"
        "MEDICATIONS ON ADMISSION:\n"
        "(A series of drug names, separated by commas, remove dosage information e.g. 24mg . Maybe None.)\n"
        "DISCHARGE MEDICATIONS:\n"
        "(A series of drug names, separated by commas, remove dosage information e.g. 24mg . Maybe None.)\n"
        "Note:" + note + "\n"
        "Summarize result in five aspects in a concise paragraph without any other words:\n"
    )
    return get_msg(prompt)


def split_string(s: str, splitted_num: int):
    split_indices = [i * len(s) // splitted_num for i in range(1, splitted_num)]

    result = []
    start = 0
    for index in split_indices:
        dot_pos = s.find(".", index)
        nl_pos = s.find("\n", index)

        candidates = [pos for pos in (dot_pos, nl_pos) if pos != -1]
        end_0 = min(candidates) if candidates else -1

        end_new = s.find("\n\n", index)
        if end_new != -1 and end_0 != -1 and abs(end_new - end_0) < 200:
            end = end_new
        else:
            end = end_new if end_new != -1 else end_0

        if end == -1:
            end = len(s)

        result.append(s[start : end + 1])
        start = end + 1

    result.append(s[start:])
    return result


from langchain_text_splitters import RecursiveCharacterTextSplitter
def devide_list_smart(origin_text_list, chunk_size=3500, chunk_overlap=500):
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="MODEL_NAME", 
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap, 
        separators=["\n\n", "\n", ".", " ", ""] #
    )
    
    new_text_list = []
    for text in origin_text_list:
        chunks = text_splitter.split_text(text)
        new_text_list.extend(chunks)
        
    return new_text_list


def check_note(note: str) -> bool:
    up = note.upper()
    idx1 = up.find("HISTORY OF PRESENT ILLNESS")
    idx2 = up.find("PAST MEDICAL HISTORY")
    idx3 = up.find("ALLERGIES")
    idx4 = up.find("MEDICATIONS ON ADMISSION")
    idx5 = up.find("DISCHARGE MEDICATIONS")

    if idx1 == -1 or idx2 == -1 or idx3 == -1 or idx4 == -1 or idx5 == -1:
        return False
    if not (idx1 < idx2 < idx3 < idx4 < idx5):
        return False
    return True



base_dir = ""
input_csv = base_dir + "data/data4LLM.csv"


note_simp_csv = base_dir + "data/tmp/note_simp.csv"
note_simp_bad_csv = base_dir + "data/tmp/note_simp_bad_format.csv"
df = pd.read_csv(input_csv)

df = df[~df["notes_discharge_summary"].isna()].reset_index(drop=True)

processed_ids = get_processed_ids(note_simp_csv, "HADM_ID")

df_to_process = df[~df["HADM_ID"].isin(processed_ids)].reset_index(drop=True)

if len(df_to_process) == 0:
    pass
else:
    simp_cols = ["SUBJECT_ID", "HADM_ID", "NOTE"]
    bad_cols = ["SUBJECT_ID", "HADM_ID", "PART_INDEX", "RAW_TEXT", "MODEL_OUTPUT"]

    for _, row in tqdm(df_to_process.iterrows(), total=len(df_to_process), desc="Step 1 Processing"):
        sid, hid, notes, bads = generate_note_for_row(row)
        
        if notes:
            rows_to_save = [{"SUBJECT_ID": sid, "HADM_ID": hid, "NOTE": n} for n in notes]
            append_to_csv(rows_to_save, note_simp_csv, simp_cols)
        
        if bads:
            append_to_csv(bads, note_simp_bad_csv, bad_cols)
        
        if not notes and not bads:
             append_to_csv({
                 "SUBJECT_ID": sid, "HADM_ID": hid, 
                 "PART_INDEX": -1, "RAW_TEXT": "EMPTY_RESULT", "MODEL_OUTPUT": "No valid output"
             }, note_simp_bad_csv, bad_cols)

history_csv = base_dir + "data/tmp/history_of_present_illness.csv"
note_simp_csv = base_dir + "data/tmp/note_simp.csv" 

note_simp_df = pd.read_csv(note_simp_csv)
note_simp_df = note_simp_df.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)

idx = 0
con_hpi_rows = [] 

while idx < len(note_simp_df):
    sid = note_simp_df.loc[idx, "SUBJECT_ID"]
    hid = note_simp_df.loc[idx, "HADM_ID"]

    visit_note = " "
    note_part = note_simp_df.loc[idx, "NOTE"]
    up = str(note_part).upper()
    start = up.find("HISTORY OF PRESENT ILLNESS")
    end = up.find("PAST MEDICAL HISTORY")
    hpi_text = note_part[start + len("HISTORY OF PRESENT ILLNESS:") : end].strip()
    visit_note += hpi_text

    while (
        idx + 1 < len(note_simp_df)
        and note_simp_df.loc[idx + 1, "HADM_ID"] == hid
    ):
        idx += 1
        visit_note += "  +  "
        note_part = note_simp_df.loc[idx, "NOTE"]
        up = str(note_part).upper()
        start = up.find("HISTORY OF PRESENT ILLNESS")
        end = up.find("PAST MEDICAL HISTORY")
        hpi_text = note_part[start + len("HISTORY OF PRESENT ILLNESS:") : end].strip()
        visit_note += hpi_text

    con_hpi_rows.append(
        {
            "SUBJECT_ID": sid,
            "HADM_ID": hid,
            "CON_NOTE": visit_note,
        }
    )
    idx += 1

con_hpi_df = pd.DataFrame(con_hpi_rows)

processed_ids = get_processed_ids(history_csv, "HADM_ID")

to_process_df = con_hpi_df[~con_hpi_df["HADM_ID"].isin(processed_ids)].reset_index(drop=True)

if len(to_process_df) == 0:
    pass
else:
    fieldnames = ["SUBJECT_ID", "HADM_ID", "history of present illness"]
    
    for _, row in tqdm(to_process_df.iterrows(), total=len(to_process_df), desc="Step 2.1 Generating"):
        sid = row["SUBJECT_ID"]
        hid = row["HADM_ID"]
        note = row["CON_NOTE"]

        prompt = f"""
I'll provide you with an input containing the history of present illness for a patient. Your task is to:
1.Retain the descriptions of the patient's history of present illness before admission and on admission, while removing all descriptions after admission and at discharge.
2.Consolidate the text to produce a concise output.

input: {note}

You only need to answer the refined results, no other explanation is needed!

output:
"""
        try:
            result = get_msg(prompt)
            
            row_data = {
                "SUBJECT_ID": sid,
                "HADM_ID": hid,
                "history of present illness": result,
            }
            append_to_csv(row_data, history_csv, fieldnames)
            
        except Exception as e:
            logger.error(f"Error processing HADM_ID {hid}: {e}")
            continue

print("Step 2.1 完成。")

# %% [markdown]

# %%

past_csv = base_dir + "data/tmp/past_medical_history.csv"
note_simp_csv = base_dir + "data/tmp/note_simp.csv" 

note_simp_df = pd.read_csv(note_simp_csv)
note_simp_df = note_simp_df.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)

idx = 0
con_pmh_rows = []

while idx < len(note_simp_df):
    sid = note_simp_df.loc[idx, "SUBJECT_ID"]
    hid = note_simp_df.loc[idx, "HADM_ID"]

    visit_note = " "
    note_part = note_simp_df.loc[idx, "NOTE"]
    up = str(note_part).upper()
    start = up.find("PAST MEDICAL HISTORY")
    end = up.find("ALLERGIES")
    pmh_text = note_part[start + len("PAST MEDICAL HISTORY:") : end].strip()
    visit_note += pmh_text

    while (
        idx + 1 < len(note_simp_df)
        and note_simp_df.loc[idx + 1, "HADM_ID"] == hid
    ):
        idx += 1
        visit_note += "  +  "
        note_part = note_simp_df.loc[idx, "NOTE"]
        up = str(note_part).upper()
        start = up.find("PAST MEDICAL HISTORY")
        end = up.find("ALLERGIES")
        pmh_text = note_part[start + len("PAST MEDICAL HISTORY:") : end].strip()
        visit_note += pmh_text

    con_pmh_rows.append(
        {
            "SUBJECT_ID": sid,
            "HADM_ID": hid,
            "CON_NOTE": visit_note,
        }
    )
    idx += 1

con_pmh_df = pd.DataFrame(con_pmh_rows)

processed_ids = get_processed_ids(past_csv, "HADM_ID")
print(f"Step 2.1 总任务数: {len(con_pmh_df)}, 已完成: {len(processed_ids)}")

to_process_df = con_pmh_df[~con_pmh_df["HADM_ID"].isin(processed_ids)].reset_index(drop=True)

if len(to_process_df) == 0:
    pass
else:
    fieldnames = ["SUBJECT_ID", "HADM_ID", "past medical history"]
    
    for _, row in tqdm(to_process_df.iterrows(), total=len(to_process_df), desc="Step 2.2 Generating"):
        sid = row["SUBJECT_ID"]
        hid = row["HADM_ID"]
        note = row["CON_NOTE"]
        prompt = f"""
I'll provide you with input containing a patient's past medical history. I need you to consolidate the text and output a concise summary.

input: {note}

You only need to answer the refined results, no other explanation is needed!

output:
""" 
        try:
            result = get_msg(prompt)
            
            row_data = {
                "SUBJECT_ID": sid,
                "HADM_ID": hid,
                "past medical history": result,
            }
            append_to_csv(row_data, past_csv, fieldnames)
        except Exception as e:
            continue

allergy_csv = base_dir + "data/tmp/allergies.csv"
note_simp_csv = base_dir + "data/tmp/note_simp.csv"

note_simp_df = pd.read_csv(note_simp_csv)
note_simp_df = note_simp_df.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)

idx = 0
con_allergy_rows = []

while idx < len(note_simp_df):
    sid = note_simp_df.loc[idx, "SUBJECT_ID"]
    hid = note_simp_df.loc[idx, "HADM_ID"]

    visit_note = " "
    note_part = note_simp_df.loc[idx, "NOTE"]
    up = str(note_part).upper()
    start = up.find("ALLERGIES")
    end = up.find("MEDICATIONS ON ADMISSION")
    al_text = note_part[start + len("ALLERGIES:") : end].strip()
    visit_note += al_text

    while (
        idx + 1 < len(note_simp_df)
        and note_simp_df.loc[idx + 1, "HADM_ID"] == hid
    ):
        idx += 1
        visit_note += "  +  "
        note_part = note_simp_df.loc[idx, "NOTE"]
        up = str(note_part).upper()
        start = up.find("ALLERGIES")
        end = up.find("MEDICATIONS ON ADMISSION")
        al_text = note_part[start + len("ALLERGIES:") : end].strip()
        visit_note += al_text

    con_allergy_rows.append(
        {
            "SUBJECT_ID": sid,
            "HADM_ID": hid,
            "CON_NOTE": visit_note,
        }
    )
    idx += 1

con_allergy_df = pd.DataFrame(con_allergy_rows)

processed_ids = get_processed_ids(allergy_csv, "HADM_ID")
to_process_df = con_allergy_df[~con_allergy_df["HADM_ID"].isin(processed_ids)].reset_index(drop=True)


if len(to_process_df) == 0:
    pass
else:
    fieldnames = ["SUBJECT_ID", "HADM_ID", "allergies"]
    for _, row in tqdm(to_process_df.iterrows(), total=len(to_process_df), desc="Step 2.3 Generating"):
        sid = row["SUBJECT_ID"]
        hid = row["HADM_ID"]
        note = row["CON_NOTE"]
        prompt = f"""
This is a extraction task.
I'm going to give you an input3, which is a bunch of drugs. I need you to extract all the drug names for me from input3, and output3 the corresponding list.
You only need to output3 a list! Do not output any other words.
The amount of allergy drug exported will not be large.

Here are some of the input and output sample:
input1:No Known Allergies to Drugs.
output1:
[]
input2:cefazolin, penicillins.
output2:
[cefazolin, penicillins]

input3:{note}
output3:
"""
        try:
            result = get_msg(prompt)
            row_data = {
                "SUBJECT_ID": sid,
                "HADM_ID": hid,
                "allergies": result,
            }
            append_to_csv(row_data, allergy_csv, fieldnames)
        except Exception as e:
            logger.error(f"Error processing HADM_ID {hid}: {e}")
            continue


med_csv = base_dir + "data/tmp/med_on_adm.csv"
note_simp_csv = base_dir + "data/tmp/note_simp.csv" 

note_simp_df = pd.read_csv(note_simp_csv)
note_simp_df = note_simp_df.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)

idx = 0
con_med_rows = []

while idx < len(note_simp_df):
    sid = note_simp_df.loc[idx, "SUBJECT_ID"]
    hid = note_simp_df.loc[idx, "HADM_ID"]

    visit_note = " "
    note_part = note_simp_df.loc[idx, "NOTE"]
    up = str(note_part).upper()
    start = up.find("MEDICATIONS ON ADMISSION")
    end = up.find("DISCHARGE MEDICATIONS")
    med_text = note_part[start + len("MEDICATIONS ON ADMISSION:") : end].strip()
    visit_note += med_text

    while (
        idx + 1 < len(note_simp_df)
        and note_simp_df.loc[idx + 1, "HADM_ID"] == hid
    ):
        idx += 1
        visit_note += "  +  "
        note_part = note_simp_df.loc[idx, "NOTE"]
        up = str(note_part).upper()
        start = up.find("MEDICATIONS ON ADMISSION")
        end = up.find("DISCHARGE MEDICATIONS")
        med_text = note_part[start + len("MEDICATIONS ON ADMISSION:") : end].strip()
        visit_note += med_text

    con_med_rows.append(
        {
            "SUBJECT_ID": sid,
            "HADM_ID": hid,
            "CON_NOTE": visit_note,
        }
    )
    idx += 1

con_med_df = pd.DataFrame(con_med_rows)

processed_ids = get_processed_ids(med_csv, "HADM_ID")

to_process_df = con_med_df[~con_med_df["HADM_ID"].isin(processed_ids)].reset_index(drop=True)
if len(to_process_df) == 0:
    pass
else:
    fieldnames = ["SUBJECT_ID", "HADM_ID", "med_on_adm"]
    for _, row in tqdm(to_process_df.iterrows(), total=len(to_process_df), desc="Step 2.4 Generating"):
        sid = row["SUBJECT_ID"]
        hid = row["HADM_ID"]
        note = row["CON_NOTE"]
        prompt = f"""
This is a extraction task.
I'm going to give you an input3, which is a bunch of drugs. I need you to extract all the drug names for me from input3, and output the corresponding list.
You only need to output3 a list! Do not output any other words. Don't include dosage information.
The amount of allergy drug exported will not be large.

Here are some of the input and output sample:
input1:Nifedipine XL 325 mg daily, Calcitriol 32 mg, Lisinopril, Aspirin, Lasix, Glyburide, Clonidine, Zoloft, Simvastatin, Tums, Procrit, Lupron, Niferex.
output1:[Nifedipine XL, Calcitriol, Lisinopril, Aspirin, Lasix, Glyburide, Clonidine, Zoloft, Simvastatin, Tums, Procrit, Lupron, Niferex]

input2: None listed.
output2:[]


input3:{note}
output3:
"""        
        try:
            result = get_msg(prompt)
            row_data = {
                "SUBJECT_ID": sid,
                "HADM_ID": hid,
                "med_on_adm": result,
            }
            append_to_csv(row_data, med_csv, fieldnames)
        except Exception as e:
            logger.error(f"Error processing HADM_ID {hid}: {e}")
            continue

original_df = pd.read_csv(input_csv)

history_df = pd.read_csv(base_dir + "data/tmp/history_of_present_illness.csv")
pmh_df = pd.read_csv(base_dir + "data/tmp/past_medical_history.csv")
allergy_df = pd.read_csv(base_dir + "data/tmp/allergies.csv")
med_df = pd.read_csv(base_dir + "data/tmp/med_on_adm.csv")

merged = (
    original_df
    .merge(history_df, on=["SUBJECT_ID", "HADM_ID"], how="left")
    .merge(pmh_df, on=["SUBJECT_ID", "HADM_ID"], how="left")
    .merge(allergy_df, on=["SUBJECT_ID", "HADM_ID"], how="left")
    .merge(med_df, on=["SUBJECT_ID", "HADM_ID"], how="left")
)

if "notes_discharge_summary" in merged.columns:
    merged = merged.drop(columns=["notes_discharge_summary"])

final_cols = [
    "SUBJECT_ID", "HADM_ID", "GENDER", "AGE", "ADMITTIME",
    "diagnose", "procedure", "drug_name",
    "diag_id", "pro_id", "drug_id",
    "diag_code", "pro_code", "drug_code",
    "history of present illness",
    "past medical history",
    "allergies",
    "med_on_adm",
]

merged = merged[final_cols]

final_csv = base_dir + "data/tmp/data4LLM_with_note.csv"
    
merged.to_csv(final_csv, index=False)

