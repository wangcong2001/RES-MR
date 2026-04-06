import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM


def mean_pooling_from_embeddings(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def encode_texts_with_embedding(
    texts,
    tokenizer,
    embedding_layer,
    device,
    batch_size: int = 64,
    max_length: int = 64,
):
    all_embeddings = []

    embedding_layer.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)           
            attention_mask = enc["attention_mask"].to(device) 

            token_emb = embedding_layer(input_ids)            
            sent_emb = mean_pooling_from_embeddings(token_emb, attention_mask)  # [B, H]
            all_embeddings.append(sent_emb.cpu())

    return torch.cat(all_embeddings, dim=0)  # [N, H]


def build_embeddings_for_dict(
    id2name: dict,
    tokenizer,
    embedding_layer,
    device,
    batch_size: int = 64,
    max_length: int = 64,
    prefix: str | None = None,
):
    ids = sorted(id2name.keys())
    if prefix is None:
        texts = [id2name[_id] if id2name[_id] is not None else "" for _id in ids]
    else:
        texts = [
            f"{prefix}: {id2name[_id]}" if id2name[_id] is not None else f"{prefix}: unknown"
            for _id in ids
        ]

    embeddings = encode_texts_with_embedding(
        texts,
        tokenizer,
        embedding_layer,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )

    id2idx = { _id: idx for idx, _id in enumerate(ids) }
    return id2idx, embeddings


def main(args):
    phase1_dir = Path(args.phase1_dir)
    assert phase1_dir.exists(), f"{phase1_dir}"

    # ---------- 1. 读取映射 ----------
    drug_id2name_path = phase1_dir / "drug_id2name.json"
    eff_label_path = phase1_dir / "label_id2name_eff.json"
    risk_label_path = phase1_dir / "label_id2name_risk.json"

    with drug_id2name_path.open("r", encoding="utf-8") as f:
        drug_id2name = json.load(f)

    with eff_label_path.open("r", encoding="utf-8") as f:
        eff_label_id2name = json.load(f)

    with risk_label_path.open("r", encoding="utf-8") as f:
        risk_label_id2name = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    full_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )

    embed_tokens = full_model.model.embed_tokens         
    emb_weight = embed_tokens.weight.detach().clone()    
    hidden_dim = emb_weight.size(1)
    print(f"Embedding matrix shape: {emb_weight.shape} (vocab_size, dim={hidden_dim})")

    embedding_layer = nn.Embedding.from_pretrained(
        emb_weight.to(device),
        freeze=True,
        padding_idx=tokenizer.pad_token_id,
    )

    del full_model
    torch.cuda.empty_cache()

    drug_id2idx, drug_embeddings = build_embeddings_for_dict(
        drug_id2name,
        tokenizer,
        embedding_layer,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        prefix="Drug",
    )
    eff_id2idx, eff_embeddings = build_embeddings_for_dict(
        eff_label_id2name,
        tokenizer,
        embedding_layer,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        prefix="Indication or disease",
    )
    risk_id2idx, risk_embeddings = build_embeddings_for_dict(
        risk_label_id2name,
        tokenizer,
        embedding_layer,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        prefix="Side effect or risk",
    )
    if args.to_fp32:
        drug_embeddings = drug_embeddings.float()
        eff_embeddings = eff_embeddings.float()
        risk_embeddings = risk_embeddings.float()

    drug_out = {
        "model_name": args.model_name,
        "id2idx": drug_id2idx,
        "embeddings": drug_embeddings,
    }
    eff_out = {
        "model_name": args.model_name,
        "id2idx": eff_id2idx,
        "embeddings": eff_embeddings,
    }
    risk_out = {
        "model_name": args.model_name,
        "id2idx": risk_id2idx,
        "embeddings": risk_embeddings,
    }

    torch.save(drug_out, phase1_dir / "drug_embeddings.pt")
    torch.save(eff_out, phase1_dir / "eff_label_embeddings.pt")
    torch.save(risk_out, phase1_dir / "risk_label_embeddings.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase1_dir",
        type=str,
        default="DIR",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="MODEL_PATH",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
    )
    parser.add_argument(
        "--to_fp32",
        action="store_true",
    )
    args = parser.parse_args()
    main(args)
