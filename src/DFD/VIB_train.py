from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from VIB_data import DrugEffRiskDataset
from VIB_eval import evaluate_double_dissociation
from VIB_model import DualFactorEncoder, SemanticProjector, VIBDisentanglementLoss


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("phase1_train")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def collate_fn(batch):
    return {
        "drug_id": [item["drug_id"] for item in batch],
        "drug_emb": torch.stack([item["drug_emb"] for item in batch], dim=0),
        "eff_pos": torch.stack([item["eff_pos"] for item in batch], dim=0),
        "eff_neg": torch.stack([item["eff_neg"] for item in batch], dim=0),
        "risk_pos": torch.stack([item["risk_pos"] for item in batch], dim=0),
        "risk_neg": torch.stack([item["risk_neg"] for item in batch], dim=0),
    }


def set_requires_grad(m: torch.nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad = flag


def train_one_epoch(
    model,
    proj_eff,
    proj_risk,
    criterion,
    dataloader,
    optimizer,
    device,
    logger,
    kl_scale: float,
    log_interval=50,
):
    model.train()
    proj_eff.train()
    proj_risk.train()

    running = {
        "loss_total": 0.0,
        "loss_cls": 0.0,
        "loss_orth": 0.0,
        "loss_ib": 0.0,
        "loss_var_risk": 0.0,
        "eff_pos_logit": 0.0,
        "eff_neg_logit": 0.0,
        "risk_pos_logit": 0.0,
        "risk_neg_logit": 0.0,
    }
    n_batches = 0
    total_loss = []

    for step, batch in enumerate(dataloader, start=1):
        drug_emb = batch["drug_emb"].to(device)
        eff_pos = batch["eff_pos"].to(device)
        eff_neg = batch["eff_neg"].to(device)
        risk_pos = batch["risk_pos"].to(device)
        risk_neg = batch["risk_neg"].to(device)

        outputs = model(drug_emb)
        losses = criterion(outputs, eff_pos, eff_neg, risk_pos, risk_neg, proj_eff, proj_risk, kl_scale=kl_scale)

        optimizer.zero_grad()
        losses["loss_total"].backward()

        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(proj_eff.parameters()) + list(proj_risk.parameters()),
            1.0,
        )
        optimizer.step()

        total_loss.append(losses["loss_total"].item())

        for k in running.keys():
            if k in losses:
                running[k] += float(losses[k].detach().item())
        n_batches += 1

        if step % log_interval == 0:
            avg = {k: v / n_batches for k, v in running.items()}
            logger.info(
                f"Step {step}: Total={avg['loss_total']:.4f} | "
                f"Cls={avg['loss_cls']:.4f} | Orth={avg['loss_orth']:.4f} | "
                f"IB={avg['loss_ib']:.4f} | VarR={avg['loss_var_risk']:.4f} | "
                f"Eff[+{avg['eff_pos_logit']:.2f}/-{avg['eff_neg_logit']:.2f}] | "
                f"Risk[+{avg['risk_pos_logit']:.2f}/-{avg['risk_neg_logit']:.2f}] | "
                f"kl_scale={kl_scale:.3f}"
            )
            running = {k: 0.0 for k in running}
            n_batches = 0

    logger.info(f"Epoch Loss: {sum(total_loss) / max(len(total_loss), 1):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train Phase 1 VIB Model")

    parser.add_argument("--data_dir", type=str, default="phase1_data", help="Path to processed data")
    parser.add_argument("--output_dir", type=str, default="checkpoints/phase1_vib", help="Save directory")
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--shared_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--stochastic", action="store_true", help="Enable stochastic VIB (mu/logvar + sampling)")
    parser.add_argument("--lambda_orth", type=float, default=0.5)
    parser.add_argument("--beta_kl", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--pos_weight", type=float, default=2.0)
    parser.add_argument("--lambda_var_risk", type=float, default=0.2)
    parser.add_argument("--var_gamma", type=float, default=0.5)
    parser.add_argument("--freeze_proj_epochs", type=int, default=3)
    parser.add_argument("--kl_warmup_epochs", type=int, default=5)
    parser.add_argument("--use_hard_risk_neg", action="store_true")
    parser.add_argument("--risk_knn_topk", type=int, default=100)
    parser.add_argument("--risk_hard_pool", type=int, default=300)
    parser.add_argument("--risk_hard_ratio", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir / "train.log")
    logger.info(f"Config: {args}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info("Loading dataset...")
    dataset = DrugEffRiskDataset(
        phase1_dir=args.data_dir,
        num_eff_pos=2,
        num_eff_neg=16,
        num_risk_pos=2,
        num_risk_neg=16,
        seed=args.seed,
        use_hard_risk_neg=args.use_hard_risk_neg,
        risk_knn_topk=args.risk_knn_topk,
        risk_hard_pool=args.risk_hard_pool,
        risk_hard_ratio=args.risk_hard_ratio,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    input_dim = dataset.drug_emb.shape[1]
    logger.info(f"Input dim: {input_dim}")

    model = DualFactorEncoder(
        input_dim=input_dim,
        latent_eff=args.latent_dim,
        latent_risk=args.latent_dim,
        shared_dim=args.shared_dim,
        dropout=args.dropout,
        stochastic=args.stochastic,
    ).to(device)

    proj_eff = SemanticProjector(input_dim, args.latent_dim, (args.shared_dim,)).to(device)
    proj_risk = SemanticProjector(input_dim, args.latent_dim, (args.shared_dim,)).to(device)
    criterion = VIBDisentanglementLoss(
        lambda_orth=args.lambda_orth,
        beta_kl=args.beta_kl,
        temperature=args.temperature,
        pos_weight=args.pos_weight,
        stochastic=args.stochastic,
        lambda_var_risk=args.lambda_var_risk,
        var_gamma=args.var_gamma,
        var_on_mu=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(proj_eff.parameters()) + list(proj_risk.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    best_score = -float("inf")

    for epoch in range(1, args.epochs + 1):
        logger.info(f"=== Epoch {epoch}/{args.epochs} ===")
        if epoch <= args.freeze_proj_epochs:
            set_requires_grad(proj_eff, False)
            set_requires_grad(proj_risk, False)
        else:
            set_requires_grad(proj_eff, True)
            set_requires_grad(proj_risk, True)

        if args.kl_warmup_epochs <= 0:
            kl_scale = 1.0
        else:
            kl_scale = min(1.0, epoch / float(args.kl_warmup_epochs))

        train_one_epoch(
            model,
            proj_eff,
            proj_risk,
            criterion,
            dataloader,
            optimizer,
            device,
            logger,
            kl_scale=kl_scale,
        )

        metrics = evaluate_double_dissociation(model, dataset, proj_eff, proj_risk, device)

        score = metrics.get("Disentanglement_Score", float("nan"))
        if score > best_score:
            best_score = score
            logger.info(f"New best score: {best_score:.4f}. Saving checkpoint.")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "proj_eff": proj_eff.state_dict(),
                    "proj_risk": proj_risk.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "metrics": metrics,
                },
                output_dir / "best_model.pt",
            )

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "proj_eff": proj_eff.state_dict(),
                "proj_risk": proj_risk.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            output_dir / "latest_model.pt",
        )


if __name__ == "__main__":
    main()