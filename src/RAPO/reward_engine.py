import json
import math
import os
import re
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Set

import ipdb
import torch
import torch.nn.functional as F

_STEP_RE = re.compile(
    r"<step\s+(?:\d+\s+)?diag_name=\"(.*?)\">\s*"
    r"<think>\s*(.*?)\s*</think>\s*"
    r"<action>\s*(.*?)\s*</action>\s*"
    r"</step>",
    flags=re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<(ADD|DROP|KEEP)>\s*(.*?)\s*</\1>", flags=re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*\[(.*?)\]\s*</answer>", flags=re.DOTALL | re.IGNORECASE)


def extract_text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list) and x and isinstance(x[0], dict):
        return x[0].get("content", "") or ""
    return str(x)


def _parse_bracket_list(text: str) -> List[str]:
    text = (text or "").strip()
    if not text or text == "NO_CHANGE":
        return []
    m = re.search(r"\[(.*?)\]", text, flags=re.DOTALL)
    inner = (m.group(1) if m else text) or ""
    parts = [p.strip() for p in inner.split(",")]
    return [p for p in parts if p]


def parse_plan(text: str):
    steps = []
    for m in _STEP_RE.finditer(text or ""):
        diag = (m.group(1) or "").strip()
        think = (m.group(2) or "").strip()
        action_block = m.group(3) or ""
        acts = {"ADD": [], "DROP": [], "KEEP": []}
        for tm in _TAG_RE.finditer(action_block):
            tag = tm.group(1).upper()
            val = (tm.group(2) or "").strip()
            if tag == "KEEP" and "NO_CHANGE" in val:
                acts["KEEP"] = []
            else:
                acts[tag] = _parse_bracket_list(val)
        steps.append({"diag": diag, "think": think, **acts})

    am = _ANSWER_RE.search(text or "")
    final_list = []
    if am:
        final_raw = am.group(1) or ""
        final_list = [x.strip() for x in final_raw.split(",") if x.strip()]

    ok = (len(steps) > 0) and (am is not None)
    return ok, steps, final_list


def jaccard_set(pred: List[str], gold: List[str], eps: float = 1e-8) -> float:
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    if (not p) or (not g):
        return 0.0
    inter = len(p & g)
    union = len(p | g)
    return float(inter / (union + eps))


def _cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = F.normalize(a, dim=-1, eps=eps)
    b = F.normalize(b, dim=-1, eps=eps)
    return (a * b).sum(dim=-1)


class DrugRiskLookup:
    def __init__(self, cache_path: str, device: torch.device, risk_dim: int = 128, pin_memory: bool = False):
        self.cache_path = cache_path
        self.device = device
        self.risk_dim = risk_dim
        self.pin_memory = pin_memory
        self.risk_map: Dict[str, torch.Tensor] = {}
        self.eff_map: Dict[str, torch.Tensor] = {}
        self._load_cache()

    def _load_cache(self):
        if not os.path.exists(self.cache_path):
            return
        obj = torch.load(self.cache_path, map_location="cpu")
        self.risk_map = {k: v for k, v in obj.get("risk", {}).items()}
        self.eff_map = {k: v for k, v in obj.get("eff", {}).items()}

    def _get_vec(self, name: str, kind: str) -> torch.Tensor:
        name = (name or "").strip().lower()
        if kind == "risk" and name in self.risk_map:
            v = self.risk_map[name]
        elif kind == "eff" and name in self.eff_map:
            v = self.eff_map[name]
        else:
            g = torch.Generator().manual_seed(abs(hash(name)) % (2**31))
            v = torch.randn(self.risk_dim, generator=g)
        return v

    def encode(self, names: List[str], kind: str = "risk") -> torch.Tensor:

        if not names:
            return torch.empty(0, self.risk_dim, device=self.device)
        vecs = [self._get_vec(n, kind) for n in names]
        t = torch.stack(vecs, dim=0)
        return F.normalize(t, dim=-1).to(self.device, non_blocking=self.pin_memory)



@dataclass
class RewardConfig:
    lambda_acc: float = 1.0
    lambda_eff: float = 1.0
    lambda_ddi: float = 5.0
    lambda_risk: float = 1.0
    lambda_fmt: float = 5.0
    lambda_hal: float = 5.0
    gamma: float = 8.0
    rho_min: float = 0.1
    rho_max: float = 0.8
    tau0: float = 0.20
    tau1: float = 0.25
    warmup_steps: int = 2000
    C_neg: float = 5.0
    C_low: float = 10.0
    C_high: float = 15.0
    topk_risky_frac: float = 0.1
    reward_scale: float = 1.0
    default_boundary: float = 0.4
    ddi_vocab: Optional[str] = None
    ddi_map: Optional[str] = None
    ddi_matrix: Optional[str] = None
    med_vocab_path: Optional[str] = None


class RewardEngine:
    def __init__(
        self,
        risk_lookup: DrugRiskLookup,
        config: RewardConfig,
        default_boundary: float = 0.4,
    ):
        self.lookup = risk_lookup
        self.cfg = config
        self.default_boundary = default_boundary
        self.med_vocab = self._load_vocab(config.med_vocab_path)
        self.ddi_vocab, self.ddi_name2idx, self.ddi_mat = self._load_ddi(
            config.ddi_vocab, config.ddi_map, config.ddi_matrix
        )

    def _print_groups_debug(self, prompts, completions, debug: Dict[str, Any], step: int):
        max_groups = int(getattr(self.cfg, "debug_max_groups", 2))
        max_chars = int(getattr(self.cfg, "debug_max_chars", 180))

        group_keys = debug["group_keys"]
        buckets: Dict[str, List[int]] = {}
        for i, gk in enumerate(group_keys):
            buckets.setdefault(gk, []).append(i)

        print("\n" + "=" * 120)
        print(f"[Reward Debug] step={step}  tau={debug.get('tau'):.4f}  num_groups={len(buckets)}")
        shown = 0

        for gk, idxs in buckets.items():
            shown += 1
            if shown > max_groups:
                break

            p = prompts[idxs[0]]
            if isinstance(p, list) and p and isinstance(p[0], dict):
                p_txt = "\n".join([m.get("content","") for m in p])
            else:
                p_txt = str(p)
            p_txt = p_txt.replace("\n", " ")[:200]

            jbar = debug.get("group_jbar", {}).get(gk, None)
            rho = debug.get("group_rho", {}).get(gk, None) if "group_rho" in debug else None
            print("-" * 120)
            print(f"[Group {shown}] gk={gk}  size={len(idxs)}  Jbar={jbar}  rho={rho}")
            print(f"Prompt: {p_txt}")

            for i in idxs:
                feasible = debug["feasible"][i]
                line = (
                    f"  idx={i:03d} feas={feasible} "
                    f"R_total={debug['R_total'][i]: .4f}  R_raw={debug['R_raw'][i]: .4f} | "
                    f"fmt={debug['v_fmt'][i]:.3f} hal={debug['v_hal'][i]:.3f} | "
                    f"acc={debug['R_acc'][i]:.3f} eff={debug['R_eff'][i]:.3f} | "
                    f"ddi={debug['C_ddi'][i]:.3f} risk={debug['C_risk'][i]:.3f}"
                )
                print(line)
                c = completions[i] if isinstance(completions[i], str) else str(completions[i])
                c = c.replace("\n", " ")[:max_chars]
                print(f"     completion: {c}")

    def _load_vocab(self, path: Optional[str]) -> Set[str]:
        if not path or not os.path.exists(path):
            return set()
        s = set()
        if path.endswith(".json"):
            arr = json.load(open(path, "r", encoding="utf-8"))
            for x in arr:
                s.add((x or "").strip().lower())
        else:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    t = line.strip().lower()
                    if t:
                        s.add(t)
        return s

    def _load_ddi(self, vocab_path, map_path, mat_path):
        if not (vocab_path and map_path and mat_path):
            return None, None, None
        if not (os.path.exists(vocab_path) and os.path.exists(map_path) and os.path.exists(mat_path)):
            return None, None, None
        vocab = self._load_vocab(vocab_path)
        name2idx = {k.lower().strip(): v for k, v in json.load(open(map_path, "r", encoding="utf-8")).items()}
        import pickle
        try:
            import dill
            ddi_mat = dill.load(open(mat_path, "rb"))
        except Exception:
            ddi_mat = pickle.load(open(mat_path, "rb"))
        return vocab, name2idx, ddi_mat

    def _norm(self, s: str) -> str:
        return re.sub(r"\s+", " ", (s or "").strip().lower())

    def _group_key(self, prompt: Any) -> str:
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict):
            txt = "\n".join([m.get("role", "") + ":" + (m.get("content", "") or "") for m in prompt])
        else:
            txt = str(prompt)
        return hashlib.sha1(txt.encode("utf-8")).hexdigest()[:12]

    def _zscore_by_group(self, values: List[float], group_keys: List[str], eps: float = 1e-6) -> List[float]:
        out = [0.0] * len(values)
        buckets: Dict[str, List[int]] = {}
        for i, g in enumerate(group_keys):
            buckets.setdefault(g, []).append(i)
        for g, idxs in buckets.items():
            vals = torch.tensor([values[i] for i in idxs], dtype=torch.float)
            mu = vals.mean()
            std = vals.std(unbiased=False)
            if std < eps:
                z = torch.zeros_like(vals)
            else:
                z = (vals - mu) / (std + eps)
            for i, v in zip(idxs, z.tolist()):
                out[i] = v
        return out

    def _tau(self, step: Optional[int]) -> float:
        if step is None or self.cfg.warmup_steps <= 0:
            return self.cfg.tau1
        s = min(1.0, step / self.cfg.warmup_steps)
        return self.cfg.tau0 + (self.cfg.tau1 - self.cfg.tau0) * s

    def _rho(self, j_bar: float, tau: float) -> float:
        rho = torch.sigmoid(torch.tensor(self.cfg.gamma * (j_bar - tau))).item()
        return max(self.cfg.rho_min, min(self.cfg.rho_max, rho))

    def _hallucination(self, drugs: List[str]) -> float:
        if not self.med_vocab or not drugs:
            return 0.0
        bad = [d for d in drugs if self._norm(d) not in self.med_vocab]
        return len(bad) / max(1, len(drugs))

    def _ddi_cost(self, drugs: List[str]) -> float:
        if self.ddi_name2idx is None or self.ddi_mat is None:
            return 0.0
        meds = {self._norm(d) for d in drugs}
        if self.ddi_vocab:
            meds = {m for m in meds if m in self.ddi_vocab}
        if len(meds) < 2:
            return 0.0
        idxs = [self.ddi_name2idx[m] for m in meds if m in self.ddi_name2idx]
        if len(idxs) < 2:
            return 0.0
        mat = torch.as_tensor(self.ddi_mat)
        total, ddi = 0, 0
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                total += 1
                if mat[idxs[i], idxs[j]] == 1:
                    ddi += 1
        return ddi / max(1, total)

    def _risk_cost(self, drugs: List[str], v_neg: torch.Tensor, B_p: float) -> Tuple[float, float]:
        if not drugs:
            return 0.0, B_p
        z = self.lookup.encode(drugs, kind="risk")
        sims = _cosine(z, v_neg.to(z.device)) 
        max_s = float(sims.max().item()) if sims.numel() else 0.0
        cost = float(F.relu(sims - B_p).max().item()) if sims.numel() else 0.0
        return cost, max_s

    def _eff_reward(self, drugs: List[str], v_pos: Optional[torch.Tensor]) -> float:
        if v_pos is None or v_pos.numel() == 0 or not drugs:
            return 0.0
        z = self.lookup.encode(drugs, kind="eff")
        sim = _cosine(z, v_pos.to(z.device))
        return float(sim.mean().item()) if sim.numel() else 0.0

    @torch.inference_mode()
    def compute_total_rewards(
        self,
        prompts: List[Any],
        completions: List[Any],
        gold_final_drugs: List[List[str]],
        gold_steps_json: Optional[List[str]],
        subject_id: List[str],
        cond_vec: Optional[List[List[float]]],
        tgt_drugs: Optional[List[List[str]]] = None,
        boundary_bp: Optional[List[float]] = None,
        current_step: Optional[int] = None,
        **kwargs,
    ) -> List[float]:
        n = len(completions)
        boundary_bp = boundary_bp or [None] * n
        cond_vec = cond_vec or [None] * n
        gold_steps_json = gold_steps_json or [None] * n
        tgt_drugs = tgt_drugs or [[] for _ in range(n)]

        group_keys = [self._group_key(p) for p in prompts]
        feasible = [0] * n
        v_fmt = [0.0] * n
        v_hal = [0.0] * n

        R_acc = [0.0] * n
        R_eff = [0.0] * n
        C_ddi = [0.0] * n
        C_risk = [0.0] * n
        max_s_list = [0.0] * n
        Bp_list = [self.cfg.default_boundary] * n
        pred_final_list: List[List[str]] = [[] for _ in range(n)]

        for i, comp in enumerate(completions):
            text = extract_text(comp)
            ok, psteps, pfinal = parse_plan(text)
            v_fmt[i] = 0.0 if ok else 1.0
            pfinal_norm = [self._norm(x) for x in pfinal]
            pred_final_list[i] = pfinal_norm
            v_hal[i] = self._hallucination(pfinal_norm)
            feasible[i] = 1 if (v_fmt[i] == 0.0) else 0

        feas_idx = [i for i, f in enumerate(feasible) if f == 1]
        infeas_idx = [i for i, f in enumerate(feasible) if f == 0]

        for i in feas_idx:
            g_final = [self._norm(x) for x in (gold_final_drugs[i] or [])]
            tgt = [self._norm(x) for x in (tgt_drugs[i] or [])]
            cv = cond_vec[i] or []
            Bp = boundary_bp[i] if boundary_bp[i] is not None else self.cfg.default_boundary
            Bp_list[i] = Bp
            v_pos = None
            v_neg = torch.tensor(cv, dtype=torch.float32, device=self.lookup.device)
            if v_neg.numel() >= 2 * self.lookup.risk_dim:
                v_pos = v_neg[: self.lookup.risk_dim]
                v_neg = v_neg[self.lookup.risk_dim : 2 * self.lookup.risk_dim]
            elif v_neg.numel() >= self.lookup.risk_dim:
                v_pos = None
                v_neg = v_neg[: self.lookup.risk_dim]
            else:
                v_pos = None
                v_neg = F.pad(v_neg, (0, max(0, self.lookup.risk_dim - v_neg.numel())))
            v_neg = F.normalize(v_neg, dim=-1)

            R_acc[i] = jaccard_set(pred_final_list[i], tgt) 
            R_eff[i] = self._eff_reward(pred_final_list[i], v_pos) + 0.3
            C_ddi[i] = self._ddi_cost(pred_final_list[i])
            C_risk[i], max_s_list[i] = self._risk_cost(pred_final_list[i], v_neg, Bp)

        R_acc_t = self._zscore_by_group(R_acc, group_keys)
        R_eff_t = self._zscore_by_group(R_eff, group_keys)
        C_ddi_t = self._zscore_by_group(C_ddi, group_keys)
        C_risk_t = self._zscore_by_group(C_risk, group_keys)

        group_jbar: Dict[str, float] = {}
        buckets: Dict[str, List[int]] = {}
        for i, gk in enumerate(group_keys):
            buckets.setdefault(gk, []).append(i)
        for gk, idxs in buckets.items():
            vals = [R_acc[i] for i in idxs if feasible[i] == 1]
            group_jbar[gk] = float(sum(vals) / max(1, len(vals))) if vals else 0.0

        tau = self._tau(current_step)
        R_raw = [0.0] * n
        C_soft_raw = [0.0] * n  

        for i in infeas_idx:
            R_raw[i] = -(self.cfg.lambda_hal * v_hal[i] + self.cfg.lambda_fmt * v_fmt[i])
        group_rho: Dict[str, float] = {}
        for i in feas_idx:
            gk = group_keys[i]
            rho = self._rho(group_jbar.get(gk, 0.0), tau)
            group_rho[gk] = rho 
            r_perf = self.cfg.lambda_acc * R_acc_t[i] + self.cfg.lambda_eff * R_eff_t[i]
            c_soft = self.cfg.lambda_ddi * C_ddi_t[i] + self.cfg.lambda_risk * C_risk_t[i]
            R_raw[i] = (1 - rho) * r_perf - rho * c_soft
            C_soft_raw[i] = C_ddi[i] + C_risk[i]

        topk_idx = set()
        if feas_idx and self.cfg.topk_risky_frac > 0:
            k = max(1, int(len(feas_idx) * self.cfg.topk_risky_frac))
            topk = sorted(feas_idx, key=lambda x: C_soft_raw[x], reverse=True)[:k]
            topk_idx=set(topk)
            for i in topk:
                R_raw[i] = -abs(C_soft_raw[i])

        rewards: List[float] = []
        R_raw_tensor = torch.tensor(R_raw, dtype=torch.float32)
        mu_R = R_raw_tensor.mean().item()
        sigma_R = R_raw_tensor.std(unbiased=False).item()
        for i in range(n):
            M = Bp_list[i] - max_s_list[i] 
            if M > 0:
                lower = mu_R - sigma_R
                upper = mu_R + 2 * sigma_R
            else:
                lower = mu_R - 2 * sigma_R
                upper = mu_R + sigma_R
            r_clipped = torch.clamp(torch.tensor(R_raw[i]), min=lower, max=upper).item()
            rewards.append(r_clipped * self.cfg.reward_scale)

        debug = {
            "group_keys": group_keys,
            "feasible": feasible,
            "v_fmt": v_fmt,
            "v_hal": v_hal,
            "R_acc": R_acc,
            "R_eff": R_eff,
            "C_ddi": C_ddi,
            "C_risk": C_risk,
            "R_raw": R_raw,
            "R_total": rewards,
            "tau": tau,
            "group_jbar": group_jbar,  
            "group_rho": group_rho,    
            "topk_idx": topk_idx,      
        }
        return rewards, debug

    def as_trl_reward_func(self):
        import os
        import torch

        def _reward_func(
            prompts,
            completions,
            completion_ids=None,
            gold_final_drugs=None,
            gold_steps=None,
            subject_id=None,
            cond_vec=None,
            tgt_drugs=None,
            boundary_bp=None,
            trainer_state=None,
            **kwargs,
        ):
            current_step = None
            if trainer_state is not None and hasattr(trainer_state, "global_step"):
                try:
                    current_step = int(trainer_state.global_step)
                except Exception:
                    current_step = None
            elif "global_step" in kwargs:
                try:
                    current_step = int(kwargs["global_step"])
                except Exception:
                    current_step = None
            elif "step" in kwargs:
                try:
                    current_step = int(kwargs["step"])
                except Exception:
                    current_step = None
            if os.environ.get("RANK", "0") == "0":
                step0 = None
                if trainer_state is not None and hasattr(trainer_state, "global_step"):
                    step0 = int(trainer_state.global_step)
            gold_final_drugs = gold_final_drugs or []
            gold_steps = gold_steps or []
            subject_id = subject_id or []
            cond_vec = cond_vec or []
            tgt_drugs = tgt_drugs or []
            boundary_bp = boundary_bp  

            out = self.compute_total_rewards(
                prompts=prompts,
                completions=completions,
                gold_final_drugs=gold_final_drugs,
                gold_steps_json=gold_steps,
                subject_id=subject_id,
                cond_vec=cond_vec,
                tgt_drugs=tgt_drugs,
                boundary_bp=boundary_bp,
                current_step=current_step,
                completion_ids=completion_ids,
                **kwargs,
            )
            rewards, debug = out
            if os.environ.get("RANK", "0") == "0" and getattr(self.cfg, "debug_print_groups", False):
                every = int(getattr(self.cfg, "debug_print_every", 10))
                if step is None:
                    step = -1
                if step == -1 or (every > 0 and step % every == 0):
                    self._print_groups_debug(
                        prompts=prompts,
                        completions=completions,
                        debug=debug,
                        step=step,
                    )

            return torch.tensor(rewards, dtype=torch.float, device=self.lookup.device)

        return _reward_func