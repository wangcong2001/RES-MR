# phase3/build_drug_risk_cache.py
import os
import argparse
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from VIB_model import DualFactorEncoder
def _norm_name(x: str) -> str:
    return (x or "").strip().lower()
def read_med_list(path: str) -> List[str]:
    meds = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = _norm_name(line)
            if name:
                meds.add(name)
    return sorted(meds)
def load_phase1_vib(phase1_model_path: str, input_dim: int, device: torch.device) -> DualFactorEncoder:
    vib = DualFactorEncoder(input_dim=input_dim).to(device).eval()
    ckpt = torch.load(phase1_model_path, map_location=device)
    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    vib.load_state_dict(state, strict=False)
    return vib


@torch.inference_mode()
def _encode_batch_to_pooled(
    names: List[str],
    tokenizer,
    embedding_weight_cpu: torch.Tensor,
    max_name_len: int,
) -> torch.Tensor:
    inputs = tokenizer(
        names,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_name_len,
    )
    input_ids = inputs["input_ids"]        
    attn = inputs["attention_mask"]        

    raw = F.embedding(input_ids, embedding_weight_cpu)  
    mask = attn.unsqueeze(-1).float()
    pooled = (raw * mask).sum(1) / mask.sum(1).clamp_min(1.0)  
    return pooled


@torch.inference_mode()
def encode_drugs(
    drug_names: List[str],
    tokenizer,
    embedding_weight_cpu: torch.Tensor,
    vib: DualFactorEncoder,            
    vib_device: torch.device,
    max_name_len: int = 64,
    batch_size: int = 256,
    risk_dim: int = 128,
    save_eff: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    risk_map: Dict[str, torch.Tensor] = {}
    eff_map: Optional[Dict[str, torch.Tensor]] = {} if save_eff else None

    total = len(drug_names)
    for st in range(0, total, batch_size):
        batch = drug_names[st: st + batch_size]

        pooled_cpu = _encode_batch_to_pooled(
            batch, tokenizer=tokenizer, embedding_weight_cpu=embedding_weight_cpu, max_name_len=max_name_len
        )
        pooled = pooled_cpu.to(vib_device, non_blocking=True)
        out = vib(pooled)
        if not hasattr(out, "mu_risk"):
            raise AttributeError("DualFactorEncoder output has no attribute 'mu_risk'.")
        z_risk = F.normalize(out.mu_risk, dim=-1)  
        z_risk = z_risk.to("cpu", dtype=torch.float16).contiguous()

        z_eff = None
        if save_eff:
            if hasattr(out, "mu_eff"):
                z_eff = F.normalize(out.mu_eff, dim=-1)
            elif hasattr(out, "mu_pos"):
                z_eff = F.normalize(out.mu_pos, dim=-1)
            else:
                raise AttributeError("DualFactorEncoder output has no attribute 'mu_eff' or 'mu_pos'.")
            z_eff = z_eff.to("cpu", dtype=torch.float16).contiguous()

        for i, name in enumerate(batch):
            key = _norm_name(name)
            risk_map[key] = z_risk[i]
            if save_eff and eff_map is not None:
                eff_map[key] = z_eff[i]

        if (st // batch_size) % 10 == 0:
            print(f"[cache] encoded {min(st + batch_size, total)}/{total}", flush=True)

    return risk_map, eff_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, required=True, help="")
    ap.add_argument("--phase1_model_path", type=str, required=True, help="")
    ap.add_argument("--med_txt", type=str, required=True, help="")
    ap.add_argument("--out", type=str, default="drug_risk_cache.pt", help="")
    ap.add_argument("--max_name_len", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--risk_dim", type=int, default=128)
    ap.add_argument("--input_dim", type=int, default=None, help="")
    ap.add_argument("--vib_device", type=str, default="cuda:0", help="")
    ap.add_argument("--save_eff", action="store_true", help="")
    args = ap.parse_args()

    vib_device = torch.device(args.vib_device)

    meds = read_med_list(args.med_txt)
    if not meds:
        raise RuntimeError(f"No meds found in {args.med_txt}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )
    emb = model.get_input_embeddings()
    embedding_weight_cpu = emb.weight.detach().to("cpu") 

    hidden_size = model.config.hidden_size
    del model
    input_dim = args.input_dim if args.input_dim is not None else hidden_size
    vib = load_phase1_vib(args.phase1_model_path, input_dim=input_dim, device=vib_device)
    risk_map, eff_map = encode_drugs(
        meds,
        tokenizer=tokenizer,
        embedding_weight_cpu=embedding_weight_cpu,
        vib=vib,
        vib_device=vib_device,
        max_name_len=args.max_name_len,
        batch_size=args.batch_size,
        risk_dim=args.risk_dim,
        save_eff=args.save_eff,
    )
    payload = {
        "meta": {
            "base_model": args.base_model,
            "phase1_model_path": args.phase1_model_path,
            "risk_dim": args.risk_dim,
            "input_dim": input_dim,
            "max_name_len": args.max_name_len,
            "count": len(risk_map),
            "has_eff": bool(eff_map is not None),
        },
        "risk": risk_map,
        "eff": eff_map if eff_map is not None else {},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(payload, args.out)


if __name__ == "__main__":
    main()