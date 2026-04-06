import logging
import os
import json
import sys
import dill
import ipdb
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Any, Dict, List, Tuple

module_dir = 'src/Disentangle'
sys.path.append(module_dir)
from vib import DualFactorEncoder, FactorOutputs, DisentangleBlock, FactorEncoder

                                        
base_dir = ""
reasoning_path = "output/merged_reasoning_results.jsonl"
ehr_path = "output/data4LLM_with_note.csv"
rag_path = "output/retrieval_results_phase2.pkl"
output_sft_path = "output/data_all.jsonl"         
PHASE1_CHECKPOINT = "vib/checkpoints/vib/best_model.pt"           
DRUG_EMBEDDING_PT = "output/drug_embeddings.pt" 
DRUG_ID2NAME_PATH = "output/drug_id2name.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_DIM = 128
INPUT_DIM = 4096
class Phase1Inferencer:
    def __init__(self, checkpoint_path, drug_emb_pt_path, id2name_path, input_dim=4096, latent_dim=128, shared_dim=512):
        self.device = DEVICE
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.model = DualFactorEncoder(
            input_dim=input_dim, 
            latent_eff=latent_dim, 
            latent_risk=latent_dim,
            shared_dim=shared_dim,
            stochastic=False
        ).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.eval()
        print(f"[Phase1] Loading Embeddings from {drug_emb_pt_path}...")
        emb_data = torch.load(drug_emb_pt_path, map_location="cpu")
        self.id2idx = emb_data["id2idx"]                                   
        self.drug_embeddings = emb_data["embeddings"].to(self.device)            
        print(f"[Phase1] Loading and Reversing Map from {id2name_path}...")
        with open(id2name_path, 'r', encoding='utf-8') as f:
            id2name = json.load(f)
        self.name2id = {}
        for drug_id, drug_name in id2name.items():
            if drug_name:
                self.name2id[drug_name] = drug_id
                self.name2id[drug_name.lower()] = drug_id
        print(f"   - Mapped {len(self.name2id)} drug names.")
        self.cache_emb = {}
    

    def get_raw_embedding(self, drug_name):
        if drug_name in self.cache_emb:
            return self.cache_emb[drug_name]
        drug_id = self.name2id.get(drug_name) or self.name2id.get(drug_name.lower())
        emb = None
        if drug_id and drug_id in self.id2idx:
            idx = self.id2idx[drug_id]
            emb = self.drug_embeddings[idx]
        else:
            emb = torch.zeros(self.input_dim, device=self.device)
            
        self.cache_emb[drug_name] = emb
        return emb

    def aggregate_factors(self, pos_drugs: List[str], neg_drugs: List[str]) -> List[float]:
        pos_embs = [self.get_raw_embedding(d) for d in pos_drugs]
        neg_embs = [self.get_raw_embedding(d) for d in neg_drugs]
        with torch.no_grad():
            if pos_embs:
                pos_batch = torch.stack(pos_embs)            
                out = self.model(pos_batch)                     
                v_pos = torch.mean(out.mu_eff, dim=0)        
            else:
                v_pos = torch.zeros(self.latent_dim, device=self.device)
            if neg_embs:
                neg_batch = torch.stack(neg_embs)
                out = self.model(neg_batch)
                v_neg = torch.mean(out.mu_risk, dim=0)        
            else:
                v_neg = torch.zeros(self.latent_dim, device=self.device)
        cond_vec = torch.cat([v_pos, v_neg], dim=0)
        return cond_vec.cpu().tolist()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



def _read_meds(meds_path: str | Path) -> List[str]:
    meds: List[str] = []
    with open(meds_path, "r", encoding="utf-8") as f:
        for line in f:
            m = line.strip()
            if m:
                meds.append(m)
    return meds


def _quantiles(xs: torch.Tensor, qs=(0.5, 0.9, 0.99)) -> Dict[str, float]:
    xs = xs.detach().float().cpu()
    out = {
        "mean": xs.mean().item(),
        "std": xs.std(unbiased=False).item(),
        "min": xs.min().item(),
        "max": xs.max().item(),
    }
    for q in qs:
        out[f"q{int(q*100):02d}"] = torch.quantile(xs, q).item()
    return out

def _stats_1d(xs: torch.Tensor, qs=(0.5, 0.9, 0.99)) -> Dict[str, float]:
    xs = xs.detach().float().cpu()
    out = {
        "n": int(xs.numel()),
        "mean": xs.mean().item(),
        "std": xs.std(unbiased=False).item(),
        "min": xs.min().item(),
        "max": xs.max().item(),
    }
    for q in qs:
        out[f"q{int(q*100):02d}"] = torch.quantile(xs, q).item()
    return out


@torch.no_grad()
def probe_patient_risk_adv_stats(
    inferencer,
    sft_sample: Dict[str, Any],
    meds_path: str = "data/meds.txt",
    n_drugs: int = 100,
    seed: int = 42,
    use_mu: bool = True,                                             
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    device = inferencer.device
    cond_vec = sft_sample.get("cond_vec")
    if cond_vec is None or len(cond_vec) != 256:
        raise ValueError(f"cond_vec invalid: expected len=256, got {None if cond_vec is None else len(cond_vec)}")

    cond_tensor = torch.tensor(cond_vec, dtype=torch.float32, device=device)
    v_pos = cond_tensor[:128]
    v_neg = cond_tensor[128:]

    meds = _read_meds(meds_path)
    if len(meds) == 0:
        raise ValueError(f"No meds found in: {meds_path}")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    idx = torch.randperm(len(meds), generator=g)[: min(n_drugs, len(meds))].tolist()
    sampled = [meds[i] for i in idx]

    s_risk_pos_list: List[float] = []
    risk_adv_list: List[float] = []
    z_risk_norm_list: List[float] = []
    for drug_name in sampled:
        raw_emb = inferencer.get_raw_embedding(drug_name).to(device)
        out = inferencer.model(raw_emb.unsqueeze(0))
        z_risk = (out.mu_risk if use_mu else out.z_risk).squeeze(0)
        s_risk_pos = F.cosine_similarity(z_risk, v_pos, dim=0).item()
        s_risk_neg = F.cosine_similarity(z_risk, v_neg, dim=0).item()
        risk_adv = s_risk_neg - s_risk_pos
        s_risk_pos_list.append(s_risk_pos)
        risk_adv_list.append(risk_adv)
        z_risk_norm_list.append(z_risk.norm().item())
    pos_t = torch.tensor(s_risk_pos_list)
    adv_t = torch.tensor(risk_adv_list)
    norm_t = torch.tensor(z_risk_norm_list)
    pos_stats = _stats_1d(pos_t)
    adv_stats = _stats_1d(adv_t)
    norm_stats = _stats_1d(norm_t)
    return pos_stats, adv_stats, norm_stats

@torch.no_grad()
def probe_patient_reward_saturation(
    inferencer,
    sft_sample: Dict[str, Any],
    meds_path: str = "data/meds.txt",
    n_drugs: int = 100,
    seed: int = 42,
    use_mu: bool = True,                                                     
) -> Tuple[Dict[str, float], Dict[str, float]]:
    device = inferencer.device
    cond_vec = sft_sample.get("cond_vec")
    if cond_vec is None or len(cond_vec) != 256:
        raise ValueError(f"cond_vec invalid: expected len=256, got {None if cond_vec is None else len(cond_vec)}")
    cond_tensor = torch.tensor(cond_vec, dtype=torch.float32, device=device)
    v_pos = cond_tensor[:128]
    v_neg = cond_tensor[128:]
    meds = _read_meds(meds_path)
    if len(meds) == 0:
        raise ValueError(f"No meds found in: {meds_path}")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    idx = torch.randperm(len(meds), generator=g)[: min(n_drugs, len(meds))].tolist()
    sampled = [meds[i] for i in idx]
    s_eff_list: List[float] = []
    s_risk_list: List[float] = []
    cos_pn = F.cosine_similarity(v_pos, v_neg, dim=0).item()
    for drug_name in sampled:
        raw_emb = inferencer.get_raw_embedding(drug_name).to(device)
        out = inferencer.model(raw_emb.unsqueeze(0))
        if use_mu:
            z_eff = out.mu_eff.squeeze(0)
            z_risk = out.mu_risk.squeeze(0)
        else:
            z_eff = out.z_eff.squeeze(0)
            z_risk = out.z_risk.squeeze(0)

        s_eff = F.cosine_similarity(z_eff, v_pos, dim=0).item()
        s_risk = F.cosine_similarity(z_risk, v_neg, dim=0).item()

        s_eff_list.append(s_eff)
        s_risk_list.append(s_risk)

    s_eff_t = torch.tensor(s_eff_list)
    s_risk_t = torch.tensor(s_risk_list)

    eff_stats = _quantiles(s_eff_t, qs=(0.5, 0.9, 0.99))
    risk_stats = _quantiles(s_risk_t, qs=(0.5, 0.9, 0.99))
    topk = min(10, len(s_eff_list))
    eff_topv, eff_topi = torch.topk(s_eff_t, k=topk)
    risk_topv, risk_topi = torch.topk(s_risk_t, k=topk)
    return eff_stats, risk_stats


@torch.no_grad()
def probe_embedding_density_pairwise(
    inferencer,
    meds_path: str = "data/meds.txt",
    n_drugs: int = 200,
    n_pairs: int = 2000,
    seed: int = 42,
    use_mu: bool = True,                                
) -> Tuple[Dict[str, float], Dict[str, float]]:
    device = inferencer.device
    meds = _read_meds(meds_path)
    if len(meds) == 0:
        raise ValueError(f"No meds found in: {meds_path}")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    idx = torch.randperm(len(meds), generator=g)[: min(n_drugs, len(meds))].tolist()
    sampled = [meds[i] for i in idx]
    raw_list: List[torch.Tensor] = []
    zrisk_list: List[torch.Tensor] = []
    mu_risk_list = []                      
    mu_eff_list = []                     

    for name in sampled:
        raw = inferencer.get_raw_embedding(name).to(device).float().view(-1)
        out = inferencer.model(raw.unsqueeze(0))
        zrisk = (out.mu_risk if use_mu else out.z_risk).squeeze(0).to(device).float().view(-1)
        mu_risk = out.mu_risk.squeeze(0).to(device).float().view(-1)  
        mu_eff = out.mu_eff.squeeze(0).to(device).float().view(-1)
        raw_list.append(F.normalize(raw, dim=0))
        zrisk_list.append(F.normalize(zrisk, dim=0))
        mu_risk_list.append(mu_risk.detach().cpu())                   
        mu_eff_list.append(mu_eff.detach().cpu())                   
                                
    mu_risk_mat = torch.stack(mu_risk_list, dim=0)          
    mu_eff_mat = torch.stack(mu_eff_list, dim=0)          
    raw_mat = torch.stack(raw_list, dim=0)
    zrisk_mat = torch.stack(zrisk_list, dim=0)
    raw_mat = torch.stack(raw_list, dim=0)                  
    zrisk_mat = torch.stack(zrisk_list, dim=0)            
    M = raw_mat.size(0)
    if M < 2:
        raise ValueError("Need at least 2 drugs to compute pairwise similarities.")
    i_idx = torch.randint(0, M, (n_pairs,), generator=g)
    j_idx = torch.randint(0, M, (n_pairs,), generator=g)
    mask = i_idx != j_idx
    i_idx = i_idx[mask]
    j_idx = j_idx[mask]
    if i_idx.numel() == 0:
        raise RuntimeError("Failed to sample non-identical pairs; try increasing n_pairs.")
    i_idx = i_idx[:n_pairs]
    j_idx = j_idx[:n_pairs]
    raw_cos = (raw_mat[i_idx] * raw_mat[j_idx]).sum(dim=1).detach().cpu()
    zrisk_cos = (zrisk_mat[i_idx] * zrisk_mat[j_idx]).sum(dim=1).detach().cpu()
    raw_stats = _stats_1d(raw_cos, qs=(0.5, 0.9, 0.99))
    zrisk_stats = _stats_1d(zrisk_cos, qs=(0.5, 0.9, 0.99))
    return raw_stats, zrisk_stats

def load_rag_data(path):
    logger.info(f"Loading RAG data from {path}...")
    with open(path, "rb") as f:
        rag_dict = dill.load(f)
    norm_rag_dict = {str(k): v for k, v in rag_dict.items()}
    logger.info(f"Loaded {len(norm_rag_dict)} RAG records.")
    return norm_rag_dict

def load_reasoning_data(path):
    logger.info(f"Loading reasoning data from {path}...")
    reasoning_map = {}                              
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                hadm_id = str(obj.get("HADM_ID"))
                reasoning_map[hadm_id] = obj
                count += 1
            except json.JSONDecodeError:
                continue
    logger.info(f"Loaded {count} valid reasoning records.")
    return reasoning_map

def load_ehr_data(path):
    logger.info(f"Loading EHR data from {path}...")
    df = pd.read_csv(path)
    if "ADMITTIME" in df.columns:
        df["ADMITTIME_PARSED"] = pd.to_datetime(df["ADMITTIME"], errors="coerce")
    else:
        raise ValueError("Column 'ADMITTIME' not found in EHR data.")
    df = df.sort_values(by=["SUBJECT_ID", "ADMITTIME_PARSED", "HADM_ID"], ascending=True)
    df = df.reset_index(drop=True)
    logger.info(f"Loaded {len(df)} EHR records. Unique Subjects: {df['SUBJECT_ID'].nunique()}")
    return df

def format_history_text(history_df):
    if history_df.empty:
        return "No previous hospital visits."
    summary_lines = []
    history_df = history_df.tail(3)              
    for idx, row in history_df.iterrows():
        diag = row.get("diagnose", "[]")                     
        procs = row.get("procedure", "[]")
        drugs = row.get("drug_name", "[]")
        hpi = row.get("history of present illness", "")
        pmh = row.get("past medical history", "")
        allergies = row.get("allergies", "")
        med_adm = row.get("med_on_adm", "")
        note = f'history of present illness: {hpi}; past medical history: {pmh}; allergies: {allergies}; medication on admission: {med_adm}'
        admit_time = str(row.get("ADMITTIME", "")).split(" ")[0]
        line = (f"- Visit Date: {admit_time} | "
                f"Clinical Note: {note} | "
                f"Diagnoses: {diag} | "
                f"Procedures: {procs} | "
                f"Drugs: {drugs}")
        summary_lines.append(line)
    return "\n".join(summary_lines)
def history_drug(history_df):
    history_df = history_df.tail(3) 
    drug_set = set()
    for idx, row in history_df.iterrows():
        drugs = row.get("drug_name", "[]")
        if type(drugs) == str:
            drugs = eval(drugs)
        for drug in drugs:
            drug_set.add(drug)
    return list(drug_set)

def jaccard_similarity(set1, set2):
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    if union == 0:
        return 0.0
    return intersection / union

import torch.nn.functional as F

def test_single_sample_rewards(inferencer, sft_sample, B_P, eta=2.0, alpha=5.0):
    device = inferencer.device
    flag = False
    total_count = 0
    risk_count = 0
    cond_vec_data = sft_sample.get('cond_vec')
    if not cond_vec_data or len(cond_vec_data) != 256:
        print("Error: cond_vec is invalid or has wrong dimension.")
        return
    cond_tensor = torch.tensor(cond_vec_data, dtype=torch.float32).to(device)
    v_pos = cond_tensor[:128]        
    v_neg = cond_tensor[128:]        
    target_drugs = sft_sample['target']                  
    total_eff_reward = 0.0
    total_risk_penalty = 0.0
    for drug_name in target_drugs:
        raw_emb = inferencer.get_raw_embedding(drug_name)         
        with torch.no_grad():
            output = inferencer.model(raw_emb.unsqueeze(0)) 
            z_eff = output.mu_eff.squeeze(0)
            z_risk = output.mu_risk.squeeze(0)
        s_eff = F.cosine_similarity(z_eff, v_pos, dim=0).item()
        s_risk = F.cosine_similarity(z_risk, v_neg, dim=0).item()
        margin = s_risk - B_P
        relu_margin = max(0.0, margin)
        penalty = -eta * (torch.exp(torch.tensor(alpha * relu_margin)) - 1).item()
        if margin > 0:
            risk_count += 1
        total_count += 1
        total_eff_reward += s_eff
        total_risk_penalty += penalty
    avg_eff = total_eff_reward / len(target_drugs) if target_drugs else 0
    total_score = avg_eff + total_risk_penalty
    if risk_count/total_count > 0.3:
        flag = True
    return avg_eff, total_risk_penalty, total_score, flag

def main():
    inferencer = Phase1Inferencer(
        checkpoint_path=PHASE1_CHECKPOINT,
        drug_emb_pt_path=DRUG_EMBEDDING_PT,
        id2name_path=DRUG_ID2NAME_PATH,           
        input_dim=INPUT_DIM, 
        latent_dim=LATENT_DIM
    )
    raw_stats, zrisk_stats = probe_embedding_density_pairwise(inferencer)
    rag_map = load_rag_data(rag_path)
    reasoning_map = load_reasoning_data(reasoning_path)
    print(f"Total reasoning entries: {len(reasoning_map)}")
    ehr_df = load_ehr_data(ehr_path)
    sft_data_buffer = []
    grouped = ehr_df.groupby("SUBJECT_ID", sort=False)
    
    logger.info("Starting data construction loop...")
    cnt = 0
    for subject_id, group in grouped:
        if group.empty:
            continue
        current_visit = group.iloc[-1]
        current_hadm_id = str(current_visit["HADM_ID"])
        history_df = group.iloc[:-1]
        if current_hadm_id not in reasoning_map:
            continue
        reasoning_entry = reasoning_map[current_hadm_id]
        rag_entry = rag_map.get(current_hadm_id, None) 
        if rag_entry is None:
            continue
        rag_pos = rag_entry['retrieved_positive_interventions']
        rag_neg = rag_entry['retrieved_negative_constraints']
        history_text = format_history_text(history_df)
        curr_diagnosis = current_visit.get("diagnose", "[]")
        curr_procedures = current_visit.get("procedure", "[]")
        curr_medications = current_visit.get("drug_name", "[]")
        curr_demographics = f"Gender: {current_visit.get('GENDER')}, Age: {current_visit.get('AGE')}"
        hpi = current_visit.get("history of present illness", "Not recorded")
        pmh = current_visit.get("past medical history", "Not recorded")
        allergies = current_visit.get("allergies", "Not recorded")
        med_adm = current_visit.get("med_on_adm", "Not recorded")
        curr_note = f'history of present illness: {hpi}; past medical history: {pmh}; allergies: {allergies}; medication on admission: {med_adm}'
        rag_candidates = set()
        rag_context_text = ""
        if rag_pos:
            rag_context_text += "Positive Interventions Retrieved:\n"
            for item in rag_pos:
                rag_context_text += f"- {item}\n"
                rag_candidates.add(item['drug'])
        else:
            rag_context_text += "No Positive Interventions Retrieved.\n"
        if rag_neg:
            rag_context_text += "Negative Constraints Retrieved:\n"
            for item in rag_neg:
                rag_context_text += f"- {item}\n"
        else:
            rag_context_text += "No Negative Constraints Retrieved.\n"
        target_output = reasoning_entry.get("response", "")
        if type(curr_medications) == str:
            curr_medications = eval(curr_medications)
        cur_med = list(set(curr_medications))

        history_drugs = history_drug(history_df)
        try:
            rag_pos = [d['drug'] for d in rag_pos]
            for _, hist_row in history_df.iterrows():
                hist_drugs = hist_row.get("drug_name", "[]")
                if isinstance(hist_drugs, str):
                    try:
                        hist_drug_list = eval(hist_drugs)
                    except json.JSONDecodeError:
                        hist_drug_list = []
                elif isinstance(hist_drugs, list):
                    hist_drug_list = hist_drugs
                else:
                    hist_drug_list = []
                rag_pos.extend(hist_drug_list)
                    
                rag_pos = list(set(rag_pos))
            rag_neg = [d['drug'] for d in rag_neg]
            rag_neg = list(set(rag_neg))
            cond_vec = inferencer.aggregate_factors(rag_pos, rag_neg)
        except Exception as e:
            logger.error(f"Error computing vector for {current_hadm_id}: {e}")
            cond_vec = np.random.normal(0, 1, LATENT_DIM * 2).tolist()

        sft_sample = {
            "subject_id": subject_id,
            "hadm_id": current_hadm_id,
            "rag_context_text": rag_context_text,
            "curr_demographics": curr_demographics,
            "history_text": history_text,
            "curr_note": curr_note,
            "curr_diagnosis": curr_diagnosis,
            "curr_procedures": curr_procedures,
            "output": target_output,
            "target": cur_med,
            "rag_positive": rag_pos,
            "rag_negative": rag_neg,
            "history_drugs": history_drugs,
            "rag_candidates": rag_candidates,
            "cond_vec": cond_vec,
        }
        if sft_sample["output"].strip() == '':
            cnt += 1
            print(f"Empty output for HADM_ID {current_hadm_id}, skipping.")
            continue
        BP = 0.3
        avg_eff, total_risk_penalty, total_score, flag = test_single_sample_rewards(inferencer, sft_sample, B_P=BP)
        while flag:
            BP += 0.05
            if BP > 0.7:
                break
            avg_eff, total_risk_penalty, total_score, flag = test_single_sample_rewards(inferencer, sft_sample, B_P=BP)
        print(f"Final Risk Boundary for HADM_ID {current_hadm_id}: {BP:.2f}\n\n")
        sft_sample['risk_boundary'] = BP
        sft_data_buffer.append(sft_sample)
    print(f"Total samples: {len(sft_data_buffer)}")
    def save_jsonl(data, path):
        logger.info(f"Saving {len(data)} samples to {path}...")
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")    
        logger.info("Save completed.")  
    save_jsonl(sft_data_buffer, output_sft_path)

if __name__ == "__main__":
    main()