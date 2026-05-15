"""Evaluate anomaly detection on the defect split.

For each defect image, run the MC-mask scorer to produce a pixel heatmap,
then compute:
    - image-level AUROC (assumes all defect-split images are anomalous)
    - pixel-level AUROC, AUPR
    - F1 / IoU at a calibrated threshold

Threshold is calibrated from a small normal-validation split — the q-th
quantile of normal scores.

Usage:
    python scripts/evaluate_anomaly.py \\
        --checkpoint runs/latest/best.pt \\
        --defect-dir data/synthetic/defect \\
        --normal-dir data/synthetic/normal \\
        --n-mc-passes 8
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from warpweft.models.mae import MaskedAutoencoderViT
from warpweft.anomaly.scorer import MAEAnomalyScorer
from warpweft.data.fabric_dataset import NormalFabricDataset, DefectFabricDataset
from warpweft.utils.metrics import image_auroc, pixel_auroc, pixel_aupr, f1_at_threshold, iou_at_threshold


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--defect-dir", type=str, required=True)
    p.add_argument("--normal-dir", type=str, default=None, help="optional, for threshold calibration + image-AUROC")
    p.add_argument("--n-mc-passes", type=int, default=8)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--smooth-kernel", type=int, default=5)
    p.add_argument("--threshold-quantile", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=str, default="eval_results.json")
    return p.parse_args()


def build_model_from_ckpt(ckpt, device):
    cfg = ckpt["config"]
    m = cfg["model"]
    model = MaskedAutoencoderViT(
        img_size=m["img_size"], patch_size=m["patch_size"], in_channels=m["in_channels"],
        encoder_dim=m["encoder"]["dim"], encoder_depth=m["encoder"]["depth"], encoder_heads=m["encoder"]["heads"],
        decoder_dim=m["decoder"]["dim"], decoder_depth=m["decoder"]["depth"], decoder_heads=m["decoder"]["heads"],
        mlp_ratio=m["encoder"]["mlp_ratio"], mask_ratio=m["mask_ratio"], norm_pix_loss=m["norm_pix_loss"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def main():
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model_from_ckpt(ckpt, args.device)
    print(f"[eval] loaded checkpoint · epoch {ckpt.get('epoch','?')} · val_loss {ckpt.get('val_loss','?')}")

    scorer = MAEAnomalyScorer(
        model=model,
        n_mc_passes=args.n_mc_passes,
        mask_ratio=args.mask_ratio,
        smooth_kernel=args.smooth_kernel,
        device=args.device,
    )

    # ── Defect set ────────────────────────────────────────────────────
    defect_ds = DefectFabricDataset(args.defect_dir)
    defect_loader = DataLoader(defect_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[eval] scoring {len(defect_ds)} defect images ({args.n_mc_passes}-pass MC)")

    all_heatmaps = []
    all_masks = []
    all_image_scores_def = []
    for imgs, masks in tqdm(defect_loader, desc="defect", leave=False):
        hm, img_s = scorer.score(imgs)
        all_heatmaps.append(hm.cpu())
        all_masks.append(masks)
        all_image_scores_def.append(img_s.cpu())
    defect_heatmaps = torch.cat(all_heatmaps, dim=0).numpy()
    defect_masks = torch.cat(all_masks, dim=0).numpy()
    defect_image_scores = torch.cat(all_image_scores_def, dim=0).numpy()

    # ── Normal set (optional) ────────────────────────────────────────
    normal_image_scores = None
    threshold = None
    if args.normal_dir is not None:
        normal_ds = NormalFabricDataset(args.normal_dir, augment=False)
        normal_loader = DataLoader(normal_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(f"[eval] scoring {len(normal_ds)} normal images for calibration")
        all_normal_scores = []
        all_normal_image = []
        for imgs in tqdm(normal_loader, desc="normal", leave=False):
            hm, img_s = scorer.score(imgs)
            all_normal_scores.append(hm.cpu())
            all_normal_image.append(img_s.cpu())
        normal_heatmaps = torch.cat(all_normal_scores, dim=0).numpy()
        normal_image_scores = torch.cat(all_normal_image, dim=0).numpy()
        threshold = float(np.quantile(normal_heatmaps.ravel(), args.threshold_quantile))
        print(f"[eval] threshold @ q={args.threshold_quantile}: {threshold:.6f}")

    # ── Metrics ────────────────────────────────────────────────────────
    results = {}
    px_auroc = pixel_auroc(defect_heatmaps, defect_masks)
    px_aupr = pixel_aupr(defect_heatmaps, defect_masks)
    results["pixel_auroc"] = px_auroc
    results["pixel_aupr"] = px_aupr
    print(f"[eval] pixel AUROC: {px_auroc:.4f}")
    print(f"[eval] pixel AUPR:  {px_aupr:.4f}")

    if threshold is not None:
        f1 = f1_at_threshold(defect_heatmaps, defect_masks, threshold)
        iou = iou_at_threshold(defect_heatmaps, defect_masks, threshold)
        results["threshold"] = threshold
        results["f1"] = f1
        results["iou"] = iou
        print(f"[eval] F1 @ thr:   {f1:.4f}")
        print(f"[eval] IoU @ thr:  {iou:.4f}")

    if normal_image_scores is not None:
        # Image-AUROC: defects labelled 1, normals labelled 0
        labels = np.concatenate([np.ones(len(defect_image_scores)), np.zeros(len(normal_image_scores))])
        scores = np.concatenate([defect_image_scores, normal_image_scores])
        img_auroc = image_auroc(scores, labels)
        results["image_auroc"] = img_auroc
        print(f"[eval] image AUROC: {img_auroc:.4f}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval] results saved to {out_path}")


if __name__ == "__main__":
    main()
