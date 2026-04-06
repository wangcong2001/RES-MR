
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class DrugEffRiskDataset(Dataset):

    def __init__(
        self,
        phase1_dir: str | Path,
        num_eff_pos: int = 2,
        num_eff_neg: int = 16,
        num_risk_pos: int = 2,
        num_risk_neg: int = 16,
        min_eff_labels: int = 1,
        min_risk_labels: int = 1,
        seed: int = 42,
        use_hard_risk_neg: bool = True,
        risk_knn_topk: int = 100,         
        risk_hard_pool: int = 300,        
        risk_hard_ratio: float = 0.5,     
    ) -> None:
        super().__init__()
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        phase1_dir = Path(phase1_dir)

        self.drug2eff = load_json(phase1_dir / "drug2eff.json")
        self.drug2risk = load_json(phase1_dir / "drug2risk.json")

        drug_emb_obj = torch.load(phase1_dir / "drug_embeddings.pt", map_location="cpu")
        eff_emb_obj = torch.load(phase1_dir / "eff_label_embeddings.pt", map_location="cpu")
        risk_emb_obj = torch.load(phase1_dir / "risk_label_embeddings.pt", map_location="cpu")

        self.drug_id2idx: Dict[str, int] = drug_emb_obj["id2idx"]
        self.drug_emb: torch.Tensor = drug_emb_obj["embeddings"].float()

        self.eff_id2idx: Dict[str, int] = eff_emb_obj["id2idx"]
        self.eff_emb: torch.Tensor = eff_emb_obj["embeddings"].float()

        self.risk_id2idx: Dict[str, int] = risk_emb_obj["id2idx"]
        self.risk_emb: torch.Tensor = risk_emb_obj["embeddings"].float()

        self.num_eff_pos = num_eff_pos
        self.num_eff_neg = num_eff_neg
        self.num_risk_pos = num_risk_pos
        self.num_risk_neg = num_risk_neg

        self.use_hard_risk_neg = use_hard_risk_neg
        self.risk_knn_topk = int(risk_knn_topk)
        self.risk_hard_pool = int(risk_hard_pool)
        self.risk_hard_ratio = float(risk_hard_ratio)

        self.records: List[Dict] = []
        for drug_id, eff_labels in self.drug2eff.items():
            eff_idx = sorted({self.eff_id2idx[l] for l in eff_labels if l in self.eff_id2idx})
            if len(eff_idx) < min_eff_labels:
                continue

            risk_dict = self.drug2risk.get(drug_id, {})
            risk_labels: List[str] = []
            for label_list in risk_dict.values():
                risk_labels.extend(label_list)
            risk_idx = sorted({self.risk_id2idx[l] for l in risk_labels if l in self.risk_id2idx})
            if len(risk_idx) < min_risk_labels:
                continue

            if drug_id not in self.drug_id2idx:
                continue

            self.records.append(
                {
                    "drug_id": drug_id,
                    "drug_idx": self.drug_id2idx[drug_id],
                    "eff_idx": eff_idx,
                    "risk_idx": risk_idx,
                }
            )

        self.drug_ids = [r["drug_id"] for r in self.records]

        self.all_eff_idx = list(self.eff_id2idx.values())
        self.all_risk_idx = list(self.risk_id2idx.values())
        self.risk_neighbors: List[List[int]] | None = None
        if self.use_hard_risk_neg:
            self.risk_neighbors = self._build_knn(self.risk_emb, topk=self.risk_knn_topk)

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    @torch.no_grad()
    def _build_knn(emb: torch.Tensor, topk: int) -> List[List[int]]:
        """Cosine KNN (full matrix). Suitable for vocab sizes up to ~10k."""
        x = F.normalize(emb.float(), dim=1)  # [N, D]
        sim = x @ x.t()                      # [N, N]
        sim.fill_diagonal_(-1e9)
        k = min(int(topk), sim.size(1) - 1)
        _, idx = torch.topk(sim, k=k, dim=1)
        return idx.cpu().tolist()

    def _sample_fixed(self, pool: List[int], k: int) -> List[int]:
        if len(pool) >= k:
            return self.rng.sample(pool, k)
        if not pool:
            raise RuntimeError("No labels available to sample from.")
        return [self.rng.choice(pool) for _ in range(k)]

    def _sample_negative_global(self, pool: List[int], forbid: List[int], k: int) -> List[int]:
        forbid_set = set(forbid)
        pool_size = len(pool)

        if pool_size < 2 * len(forbid_set) or pool_size < 100:
            candidates = [idx for idx in pool if idx not in forbid_set]
            if not candidates:
                candidates = pool
            if len(candidates) >= k:
                return self.rng.sample(candidates, k)
            return [self.rng.choice(candidates) for _ in range(k)]

        chosen = []
        while len(chosen) < k:
            rand_idx = pool[self.rng.randint(0, pool_size - 1)]
            if rand_idx not in forbid_set:
                chosen.append(rand_idx)
        return chosen

    def _sample_negative_risk_hard(self, pos: List[int], forbid: List[int], k: int) -> List[int]:
        assert self.risk_neighbors is not None
        forbid_set = set(forbid)

        cand: List[int] = []
        take_each = max(1, self.risk_hard_pool // max(len(pos), 1))
        for p in pos:
            neigh = self.risk_neighbors[p]
            cand.extend(neigh[:take_each])

        cand = [c for c in cand if c not in forbid_set]

        if len(cand) >= k:
            return self.rng.sample(cand, k)
        if len(cand) > 0:
            return [self.rng.choice(cand) for _ in range(k)]
        return self._sample_negative_global(self.all_risk_idx, forbid, k)

    def __getitem__(self, idx: int) -> Dict:
        record = self.records[idx]

        eff_pos_idx = self._sample_fixed(record["eff_idx"], self.num_eff_pos)
        eff_neg_idx = self._sample_negative_global(self.all_eff_idx, record["eff_idx"], self.num_eff_neg)

        risk_pos_idx = self._sample_fixed(record["risk_idx"], self.num_risk_pos)

        if self.use_hard_risk_neg:
            hard_k = int(round(self.num_risk_neg * self.risk_hard_ratio))
            hard_k = max(0, min(self.num_risk_neg, hard_k))
            global_k = self.num_risk_neg - hard_k

            risk_neg_idx = []
            if hard_k > 0:
                risk_neg_idx.extend(self._sample_negative_risk_hard(risk_pos_idx, record["risk_idx"], hard_k))
            if global_k > 0:
                risk_neg_idx.extend(self._sample_negative_global(self.all_risk_idx, record["risk_idx"], global_k))
        else:
            risk_neg_idx = self._sample_negative_global(self.all_risk_idx, record["risk_idx"], self.num_risk_neg)

        eff_pos = self.eff_emb[eff_pos_idx]
        eff_neg = self.eff_emb[eff_neg_idx]
        risk_pos = self.risk_emb[risk_pos_idx]
        risk_neg = self.risk_emb[risk_neg_idx]

        return {
            "drug_id": record["drug_id"],
            "drug_emb": self.drug_emb[record["drug_idx"]],
            "eff_pos": eff_pos,   
            "eff_neg": eff_neg,   
            "risk_pos": risk_pos, 
            "risk_neg": risk_neg, 
        }