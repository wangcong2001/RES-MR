from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

def compute_pairwise_auc(
    z: torch.Tensor,
    label_emb: torch.Tensor,
    drug2labels: Dict[str, List[str]],
    drug_id2idx: Dict[str, int],
    label_id2idx: Dict[str, int],
    projector: torch.nn.Module,
    sample_size: int = 1000
) -> float:
    device = z.device
    projector.eval()
    
    with torch.no_grad():
        label_z = projector(label_emb.to(device)) # [N_label, D]
        label_z = F.normalize(label_z, dim=-1)
        z_norm = F.normalize(z, dim=-1)
    
    pos_scores = []
    neg_scores = []
    
    drugs = list(drug2labels.keys())
    all_label_indices = list(label_id2idx.values())
    
    count = 0
    rng = np.random.default_rng(42)
    
    while count < sample_size:
        d_id = rng.choice(drugs)
        if d_id not in drug_id2idx: continue
        
        d_idx = drug_id2idx[d_id]
        pos_labels = drug2labels[d_id]
        
        valid_pos = [l for l in pos_labels if l in label_id2idx]
        if not valid_pos: continue
        pos_l_id = rng.choice(valid_pos)
        pos_l_idx = label_id2idx[pos_l_id]
        
        while True:
            neg_l_idx = rng.choice(all_label_indices)
            pos_indices_set = {label_id2idx[l] for l in valid_pos}
            if neg_l_idx not in pos_indices_set:
                break
        
        score_pos = torch.sum(z_norm[d_idx] * label_z[pos_l_idx]).item()
        score_neg = torch.sum(z_norm[d_idx] * label_z[neg_l_idx]).item()
        
        pos_scores.append(score_pos)
        neg_scores.append(score_neg)
        count += 1
        
    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_scores = pos_scores + neg_scores
    return roc_auc_score(y_true, y_scores)


def compute_correlation(z1: torch.Tensor, z2: torch.Tensor) -> float:
    z1_c = z1 - z1.mean(dim=0, keepdim=True)
    z2_c = z2 - z2.mean(dim=0, keepdim=True)
    
    cov = (z1_c.T @ z2_c) / (z1.shape[0] - 1) # [D, D]
    
    return torch.mean(torch.abs(cov)).item()


def evaluate_double_dissociation(
    model,
    dataset,
    proj_eff,
    proj_risk,
    device,
    sample_size=2000
) -> Dict[str, float]:
    model.eval()
    proj_eff.eval()
    proj_risk.eval()
    
    all_drug_emb = dataset.drug_emb.to(device)
    with torch.no_grad():
        outputs = model(all_drug_emb)
        z_eff = outputs.z_eff
        z_risk = outputs.z_risk
    
    drug2eff = dataset.drug2eff
    drug2risk_flat = {}
    for d, r_dict in dataset.drug2risk.items():
        all_r = []
        for v in r_dict.values(): all_r.extend(v)
        drug2risk_flat[d] = all_r
        
    auc_eff_on_eff = compute_pairwise_auc(
        z_eff, dataset.eff_emb, drug2eff, 
        dataset.drug_id2idx, dataset.eff_id2idx, proj_eff, sample_size
    )
    
    auc_risk_on_eff = compute_pairwise_auc(
        z_risk, dataset.eff_emb, drug2eff, 
        dataset.drug_id2idx, dataset.eff_id2idx, proj_eff, sample_size
    )
    
    auc_risk_on_risk = compute_pairwise_auc(
        z_risk, dataset.risk_emb, drug2risk_flat, 
        dataset.drug_id2idx, dataset.risk_id2idx, proj_risk, sample_size
    )
    
    auc_eff_on_risk = compute_pairwise_auc(
        z_eff, dataset.risk_emb, drug2risk_flat, 
        dataset.drug_id2idx, dataset.risk_id2idx, proj_risk, sample_size
    )
    
    corr = compute_correlation(z_eff, z_risk)
    
    return {
        "AUC_Eff_by_Eff": auc_eff_on_eff,  
        "AUC_Risk_by_Risk": auc_risk_on_risk, 
        "AUC_Eff_by_Risk": auc_risk_on_eff,   
        "AUC_Risk_by_Eff": auc_eff_on_risk,   
        "Correlation": corr,                  
        "Disentanglement_Score": (auc_eff_on_eff + auc_risk_on_risk) / 2 - (auc_risk_on_eff + auc_eff_on_risk) / 2
    }
