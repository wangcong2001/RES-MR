from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DisentangleBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.ln_eff = nn.LayerNorm(dim)
        self.ln_risk = nn.LayerNorm(dim)

        self.msg_r2e = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.msg_e2r = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

        self.gate_eff = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.gate_risk = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

        self.alpha = nn.Parameter(torch.tensor(0.5))

        self.ln_eff_2 = nn.LayerNorm(dim)
        self.ln_risk_2 = nn.LayerNorm(dim)
        self.ffn_eff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.ffn_risk = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))

    def forward(self, eff: torch.Tensor, risk: torch.Tensor):
        e = self.ln_eff(eff)
        r = self.ln_risk(risk)

        m_e = self.msg_r2e(r)
        m_r = self.msg_e2r(e)

        g_e = self.gate_eff(torch.cat([e, r], dim=-1))
        g_r = self.gate_risk(torch.cat([r, e], dim=-1))

        eff = eff - self.alpha * g_e * m_e
        risk = risk - self.alpha * g_r * m_r

        eff = eff + self.ffn_eff(self.ln_eff_2(eff))
        risk = risk + self.ffn_risk(self.ln_risk_2(risk))
        return eff, risk


class SemanticProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: Tuple[int, ...]):
        super().__init__()
        self.net = _mlp(in_dim, hidden, out_dim, dropout=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def _mlp(in_dim: int, hidden_dims: Tuple[int, ...], out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(last, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class FactorEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int, hidden: Tuple[int, ...], stochastic: bool = True):
        super().__init__()
        self.stochastic = stochastic
        out_dim = latent_dim * (2 if stochastic else 1)
        self.net = _mlp(in_dim, hidden, out_dim, dropout=0.0)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        if not self.stochastic:
            return h, None
        mu, logvar = torch.chunk(h, 2, dim=-1)
        logvar = logvar.clamp(-10.0, 10.0)
        return mu, logvar


@dataclass
class FactorOutputs:
    z_eff: torch.Tensor
    z_risk: torch.Tensor
    mu_eff: torch.Tensor
    mu_risk: torch.Tensor
    logvar_eff: Optional[torch.Tensor]
    logvar_risk: Optional[torch.Tensor]


class DualFactorEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_eff: int = 128,
        latent_risk: int = 128,
        shared_hidden: Tuple[int, ...] = (1024, 512),
        shared_dim: int = 512,
        factor_hidden: Tuple[int, ...] = (512, 256),
        num_blocks: int = 1,
        dropout: float = 0.1,
        stochastic: bool = True,
    ):
        super().__init__()
        self.stochastic = stochastic

        self.backbone = _mlp(input_dim, shared_hidden, shared_dim, dropout=dropout)

        self.pre_eff = nn.Linear(shared_dim, shared_dim)
        self.pre_risk = nn.Linear(shared_dim, shared_dim)

        self.blocks = nn.ModuleList([DisentangleBlock(dim=shared_dim, dropout=dropout) for _ in range(num_blocks)])

        self.eff_head = FactorEncoder(shared_dim, latent_eff, factor_hidden, stochastic)
        self.risk_head = FactorEncoder(shared_dim, latent_risk, factor_hidden, stochastic)

    def _sample(self, mu: torch.Tensor, logvar: Optional[torch.Tensor]) -> torch.Tensor:
        if logvar is None:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x: torch.Tensor) -> FactorOutputs:
        shared = self.backbone(x)

        eff_feat = self.pre_eff(shared)
        risk_feat = self.pre_risk(shared)

        for block in self.blocks:
            eff_feat, risk_feat = block(eff_feat, risk_feat)

        mu_eff, logvar_eff = self.eff_head(eff_feat)
        mu_risk, logvar_risk = self.risk_head(risk_feat)

        z_eff = self._sample(mu_eff, logvar_eff)
        z_risk = self._sample(mu_risk, logvar_risk)

        return FactorOutputs(
            z_eff=z_eff,
            z_risk=z_risk,
            mu_eff=mu_eff,
            mu_risk=mu_risk,
            logvar_eff=logvar_eff,
            logvar_risk=logvar_risk,
        )


def covariance_penalty(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    B = a.shape[0]
    if B < 2:
        return a.new_tensor(0.0)
    a_centered = a - a.mean(dim=0, keepdim=True)
    b_centered = b - b.mean(dim=0, keepdim=True)
    cov = (a_centered.T @ b_centered) / (B - 1)
    return torch.sum(cov ** 2)


def gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()


def relation_logits(z: torch.Tensor, label_vecs: torch.Tensor, temperature: float) -> torch.Tensor:
    z_norm = F.normalize(z, dim=-1)
    label_norm = F.normalize(label_vecs, dim=-1)
    logits = torch.bmm(label_norm, z_norm.unsqueeze(-1)).squeeze(-1)
    return logits / temperature


def variance_floor_loss(x: torch.Tensor, gamma: float = 0.5, eps: float = 1e-4) -> torch.Tensor:
    if x.size(0) < 2:
        return x.new_tensor(0.0)
    std = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).mean()


class VIBDisentanglementLoss(nn.Module):
    def __init__(
        self,
        lambda_orth: float = 0.1,
        beta_kl: float = 1e-3,
        lambda_leak: float = 0.05,
        free_nats: float = 0.0,
        temperature: float = 0.1,
        pos_weight: float = 2.0,
        stochastic: bool = True,
        lambda_var_risk: float = 0.2,
        var_gamma: float = 0.5,
        var_on_mu: bool = True,
    ):
        super().__init__()
        self.lambda_orth = lambda_orth
        self.beta_kl = beta_kl
        self.lambda_leak = lambda_leak
        self.free_nats = free_nats
        self.temperature = temperature
        self.pos_weight = pos_weight
        self.stochastic = stochastic

        self.lambda_var_risk = lambda_var_risk
        self.var_gamma = var_gamma
        self.var_on_mu = var_on_mu

    def _binary_relation_loss(self, z, pos, neg, projector):
        B, P, _ = pos.shape
        _, N, _ = neg.shape

        label_batch = torch.cat([pos, neg], dim=1) 
        proj = projector(label_batch.view(B * (P + N), -1)).view(B, P + N, -1)

        logits = relation_logits(z, proj, self.temperature)
        targets = torch.cat(
            [torch.ones(B, P, device=z.device), torch.zeros(B, N, device=z.device)],
            dim=1,
        )

        weights = torch.ones_like(targets)
        weights[:, :P] *= self.pos_weight

        loss = F.binary_cross_entropy_with_logits(logits, targets, weight=weights)
        return loss, logits[:, :P].mean(), logits[:, P:].mean()

    def _leakage_loss(self, z, other_pos, other_projector):
        B, P, _ = other_pos.shape
        if P == 0:
            return z.new_tensor(0.0)
        proj = other_projector(other_pos.view(B * P, -1)).view(B, P, -1)
        logits = relation_logits(z, proj, self.temperature)
        targets = torch.zeros_like(logits)
        return F.binary_cross_entropy_with_logits(logits, targets)

    def forward(
        self,
        outputs: FactorOutputs,
        eff_pos,
        eff_neg,
        risk_pos,
        risk_neg,
        proj_eff: SemanticProjector,
        proj_risk: SemanticProjector,
        kl_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        loss_eff, eff_pos_logit, eff_neg_logit = self._binary_relation_loss(outputs.z_eff, eff_pos, eff_neg, proj_eff)
        loss_risk, risk_pos_logit, risk_neg_logit = self._binary_relation_loss(
            outputs.z_risk, risk_pos, risk_neg, proj_risk
        )
        loss_cls = loss_eff + loss_risk

        loss_orth = covariance_penalty(outputs.mu_eff, outputs.mu_risk)

        loss_ib = outputs.z_eff.new_tensor(0.0)
        kl_eff = outputs.z_eff.new_tensor(0.0)
        kl_risk = outputs.z_eff.new_tensor(0.0)
        if self.stochastic and outputs.logvar_eff is not None and outputs.logvar_risk is not None:
            kl_eff = gaussian_kl(outputs.mu_eff, outputs.logvar_eff)
            kl_risk = gaussian_kl(outputs.mu_risk, outputs.logvar_risk)
            kl = kl_eff + kl_risk
            kl = torch.clamp(kl - self.free_nats, min=0.0)
            loss_ib = kl

        loss_leak = self._leakage_loss(outputs.z_eff, risk_pos, proj_risk) + self._leakage_loss(
            outputs.z_risk, eff_pos, proj_eff
        )

        x_risk = outputs.mu_risk if self.var_on_mu else outputs.z_risk
        loss_var_risk = variance_floor_loss(x_risk, gamma=self.var_gamma)

        loss_total = (
            loss_cls
            + self.lambda_orth * loss_orth
            + (self.beta_kl * kl_scale) * loss_ib
            + self.lambda_leak * loss_leak
            + self.lambda_var_risk * loss_var_risk
        )

        return {
            "loss_total": loss_total,
            "loss_cls": loss_cls,
            "loss_eff": loss_eff,
            "loss_risk": loss_risk,
            "loss_orth": loss_orth,
            "loss_ib": loss_ib,
            "loss_leak": loss_leak,
            "loss_var_risk": loss_var_risk,
            "kl_eff": kl_eff.detach(),
            "kl_risk": kl_risk.detach(),
            "eff_pos_logit": eff_pos_logit.detach(),
            "eff_neg_logit": eff_neg_logit.detach(),
            "risk_pos_logit": risk_pos_logit.detach(),
            "risk_neg_logit": risk_neg_logit.detach(),
        }