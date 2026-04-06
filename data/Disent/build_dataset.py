from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd


LIMITS = {
    "indication": 300,
    "off_label": 300,
    # "side_effect": 10,
    "contraindication": 20,
}

KG_DIR = Path("KG_DIR")
OUT_DIR = Path("OUT_DIR")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATHS = {
    "indication": KG_DIR / "subkg_drug_indication_disease.csv",
    "off_label": KG_DIR / "subkg_drug_off-label_use_disease.csv",
    "side_effect": KG_DIR / "subkg_drug_side_effect_effect_phenotype.csv",
    "contraindication": KG_DIR / "subkg_drug_contraindication_disease.csv",
}


def load_edges_drug_to_label(path: Path) -> Tuple[List[Tuple[str, str, str, str]], Dict[str, str], Dict[str, str]]:
    df = pd.read_csv(path)
    required_cols = {
        "relation", "x_id", "x_name", "x_type",
        "y_id", "y_name", "y_type", "y_source",
    }
    if not required_cols.issubset(set(df.columns)):
        missing = sorted(list(required_cols - set(df.columns)))
        raise ValueError(f"{missing}")

    df = df[df["x_type"] == "drug"].copy()

    edges: List[Tuple[str, str, str, str]] = []
    drug_id2name: Dict[str, str] = {}
    label_uid2name: Dict[str, str] = {}

    for _, row in df.iterrows():
        drug_id = str(row["x_id"])
        drug_name = str(row["x_name"])

        y_id = str(row["y_id"])
        y_name = str(row["y_name"])
        y_source = str(row["y_source"])

        label_uid = f"{y_source}:{y_id}"
        edges.append((drug_id, drug_name, label_uid, y_name))

        drug_id2name[drug_id] = drug_name
        label_uid2name[label_uid] = y_name

    return edges, drug_id2name, label_uid2name


def truncate_edges_per_drug(
    edges: List[Tuple[str, str, str, str]],
    max_count: int,
    relation_name: str,
) -> List[Tuple[str, str, str, str]]:
    if not edges:
        return []

    drug2items: Dict[str, List[Tuple[str, str, str, str]]] = defaultdict(list)
    for e in edges:
        drug2items[e[0]].append(e)

    final_edges: List[Tuple[str, str, str, str]] = []
    dropped = 0

    for drug_id, items in drug2items.items():
        if len(items) > max_count:
            keep = random.sample(items, max_count)
            dropped += (len(items) - max_count)
            final_edges.extend(keep)
        else:
            final_edges.extend(items)

    print(f"  [{relation_name}] 截断统计: 原始 {len(edges)} -> 保留 {len(final_edges)} (丢弃 {dropped})")
    return final_edges


def build_phase1_mappings(kg_dir: Path, out_dir: Path) -> None:
    drug2eff: Dict[str, Set[str]] = defaultdict(set)
    drug2risk: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))

    drug_id2name_global: Dict[str, str] = {}
    eff_label_id2name: Dict[str, str] = {}
    risk_label_id2name: Dict[str, str] = {}


    path_ind = PATHS["indication"]
    if path_ind.exists():
        edges, d2n, _ = load_edges_drug_to_label(path_ind)
        drug_id2name_global.update(d2n)

        edges = truncate_edges_per_drug(edges, LIMITS["indication"], "Indication")
        for drug_id, drug_name, label_uid, label_name in edges:
            drug2eff[drug_id].add(label_uid)
            eff_label_id2name[label_uid] = label_name
    else:
        print(f"  [Indication] Not found: {path_ind}")

    path_off = PATHS["off_label"]
    if path_off.exists():
        edges, d2n, _ = load_edges_drug_to_label(path_off)
        drug_id2name_global.update(d2n)

        edges = truncate_edges_per_drug(edges, LIMITS["off_label"], "Off-Label")
        for drug_id, drug_name, label_uid, label_name in edges:
            drug2eff[drug_id].add(label_uid)
            eff_label_id2name[label_uid] = label_name
    else:
        print(f"  [Off-Label] Not found: {path_off}")

    eff_vocab: Set[str] = set()
    for labels in drug2eff.values():
        eff_vocab |= set(labels)


    path_contra = PATHS["contraindication"]
    if path_contra.exists():
        edges, d2n, _ = load_edges_drug_to_label(path_contra)
        drug_id2name_global.update(d2n)

        edges = truncate_edges_per_drug(edges, LIMITS["contraindication"], "Contraindication")

        before = 0
        after = 0
        for drug_id, drug_name, label_uid, label_name in edges:
            before += 1
            if label_uid not in eff_vocab:
                continue
            after += 1
            drug2risk[drug_id]["contraindication"].add(label_uid)
            risk_label_id2name[label_uid] = label_name

    else:
        pass

    drugs_eff = set(drug2eff.keys())
    drugs_risk = set(drug2risk.keys())
    keep_drugs = drugs_eff & drugs_risk

    print(f"[Filter] drugs with eff:  {len(drugs_eff)}")
    print(f"[Filter] drugs with risk: {len(drugs_risk)}")
    print(f"[Filter] keep (eff ∩ risk): {len(keep_drugs)}")

    drug2eff = {d: drug2eff[d] for d in keep_drugs}
    drug2risk = {d: drug2risk[d] for d in keep_drugs}
    drug_id2name_global = {d: drug_id2name_global[d] for d in keep_drugs if d in drug_id2name_global}

    eff_labels_used: Set[str] = set()
    for labels in drug2eff.values():
        eff_labels_used |= set(labels)

    risk_labels_used: Set[str] = set()
    for type2labels in drug2risk.values():
        for labels in type2labels.values():
            risk_labels_used |= set(labels)

    eff_label_id2name = {uid: eff_label_id2name[uid] for uid in eff_labels_used if uid in eff_label_id2name}
    risk_label_id2name = {uid: risk_label_id2name[uid] for uid in risk_labels_used if uid in risk_label_id2name}

    eff_edge_total = sum(len(labels) for labels in drug2eff.values())
    risk_edge_total = sum(len(labels) for type2labels in drug2risk.values() for labels in type2labels.values())

    risk_type_totals = defaultdict(int)
    for _, type2labels in drug2risk.items():
        for t, labels in type2labels.items():
            risk_type_totals[t] += len(labels)

    drug2eff_json = {drug_id: sorted(list(labels)) for drug_id, labels in drug2eff.items()}

    drug2risk_json = {}
    for drug_id, type2labels in drug2risk.items():
        valid_types = {}
        for risk_type, labels in type2labels.items():
            if labels:
                valid_types[risk_type] = sorted(list(labels))
        if valid_types:
            drug2risk_json[drug_id] = valid_types

    (out_dir / "drug2eff.json").write_text(json.dumps(drug2eff_json, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "drug2risk.json").write_text(json.dumps(drug2risk_json, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "drug_id2name.json").write_text(json.dumps(drug_id2name_global, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "label_id2name_eff.json").write_text(json.dumps(eff_label_id2name, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "label_id2name_risk.json").write_text(json.dumps(risk_label_id2name, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    build_phase1_mappings(KG_DIR, OUT_DIR)