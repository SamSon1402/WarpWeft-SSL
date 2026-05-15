"""Self-supervised MAE pretraining on unlabelled fabric crops.

Loss is MSE reconstruction on masked patches only. No defect labels are
ever touched — this is the whole point.

Usage:
    python scripts/pretrain_ssl.py \\
        --data-dir data/synthetic/normal \\
        --epochs 20 --batch-size 16 --device cuda
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from warpweft.models.mae import MaskedAutoencoderViT
from warpweft.data.fabric_dataset import NormalFabricDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--img-size", type=int, default=None, help="override config img_size (must match data)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_run_dir(run_name: str = None) -> Path:
    Path("runs").mkdir(exist_ok=True)
    if run_name is None:
        run_name = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / run_name
    run_dir.mkdir(exist_ok=True)
    latest = Path("runs/latest")
    if latest.exists() or latest.is_symlink():
        try:
            latest.unlink()
        except IsADirectoryError:
            import shutil; shutil.rmtree(latest)
    try:
        latest.symlink_to(run_dir.resolve(), target_is_directory=True)
    except (OSError, NotImplementedError):
        pass
    return run_dir


def warmup_cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_one_epoch(model, loader, optim, scaler, base_lr, device, amp,
                    epoch: int, total_epochs: int, warmup_steps: int):
    model.train()
    pbar = tqdm(loader, desc=f"pretrain[{epoch+1}/{total_epochs}]", leave=False)
    losses = []
    steps_per_epoch = max(len(loader), 1)
    total_steps = total_epochs * steps_per_epoch
    for i, x in enumerate(pbar):
        global_step = epoch * steps_per_epoch + i
        lr = warmup_cosine_lr(global_step, total_steps, warmup_steps, base_lr)
        for g in optim.param_groups:
            g["lr"] = lr

        x = x.to(device, non_blocking=True)
        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast(device, enabled=amp and device == "cuda"):
            loss, _, _ = model(x)
        if amp and device == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        losses.append(loss.item())
        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    losses = []
    for x in tqdm(loader, desc="val", leave=False):
        x = x.to(device, non_blocking=True)
        loss, _, _ = model(x)
        losses.append(loss.item())
    return sum(losses) / max(len(losses), 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    cfg = load_config(args.config)
    if args.mask_ratio is not None:
        cfg["model"]["mask_ratio"] = args.mask_ratio
    if args.img_size is not None:
        cfg["model"]["img_size"] = args.img_size

    run_dir = make_run_dir(args.run_name)
    print(f"[pretrain] run dir = {run_dir}")

    # Dataset
    full_ds = NormalFabricDataset(args.data_dir, augment=True, seed=args.seed)
    n_total = len(full_ds)
    n_val = max(1, n_total // 10)
    n_train = n_total - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    print(f"[pretrain] dataset · {n_train} train · {n_val} val crops")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(args.device == "cuda"), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(args.device == "cuda"))

    # Model
    m = cfg["model"]
    model = MaskedAutoencoderViT(
        img_size=m["img_size"],
        patch_size=m["patch_size"],
        in_channels=m["in_channels"],
        encoder_dim=m["encoder"]["dim"],
        encoder_depth=m["encoder"]["depth"],
        encoder_heads=m["encoder"]["heads"],
        decoder_dim=m["decoder"]["dim"],
        decoder_depth=m["decoder"]["depth"],
        decoder_heads=m["decoder"]["heads"],
        mlp_ratio=m["encoder"]["mlp_ratio"],
        mask_ratio=m["mask_ratio"],
        norm_pix_loss=m["norm_pix_loss"],
    ).to(args.device)
    print(f"[pretrain] model · {model.num_parameters()/1e6:.1f}M params · device={args.device}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device == "cuda")

    warmup_steps = int(cfg["train"].get("warmup_epochs", 2) * max(len(train_loader), 1))

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "_args": vars(args)}, f)

    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optim, scaler, args.lr, args.device, args.amp,
            epoch, args.epochs, warmup_steps,
        )
        val_loss = evaluate(model, val_loader, args.device)
        dt = time.time() - t0
        print(f"epoch {epoch+1:>2}/{args.epochs} · train_loss={train_loss:.5f} · val_loss={val_loss:.5f} · {dt:.1f}s")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "time_s": dt})

        ckpt = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "val_loss": val_loss,
        }
        torch.save(ckpt, run_dir / "last.pt")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(ckpt, run_dir / "best.pt")
            print(f"  ✓ new best val_loss={best_loss:.5f} → saved best.pt")

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[pretrain] done. best val_loss = {best_loss:.5f}")


if __name__ == "__main__":
    main()
