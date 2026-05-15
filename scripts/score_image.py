"""Score a single image and save the 4-panel mosaic visualization.

Mosaic layout:
    [ original | masked input | reconstruction | anomaly heatmap ]

Usage:
    python scripts/score_image.py \\
        --checkpoint runs/latest/best.pt \\
        --image data/synthetic/defect/img_000.npy \\
        --output scored/img_000.png
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from warpweft.models.mae import MaskedAutoencoderViT
from warpweft.anomaly.scorer import MAEAnomalyScorer
from warpweft.utils.visualization import make_mosaic, build_masked_input, anomaly_overlay


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--image", type=str, required=True, help="path to (3,H,W) .npy crop")
    p.add_argument("--n-mc-passes", type=int, default=8)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=str, default="scored/scored.png")
    p.add_argument("--also-overlay", action="store_true", help="save an overlay PNG too")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m = cfg["model"]
    model = MaskedAutoencoderViT(
        img_size=m["img_size"], patch_size=m["patch_size"], in_channels=m["in_channels"],
        encoder_dim=m["encoder"]["dim"], encoder_depth=m["encoder"]["depth"], encoder_heads=m["encoder"]["heads"],
        decoder_dim=m["decoder"]["dim"], decoder_depth=m["decoder"]["depth"], decoder_heads=m["decoder"]["heads"],
        mlp_ratio=m["encoder"]["mlp_ratio"], mask_ratio=m["mask_ratio"], norm_pix_loss=m["norm_pix_loss"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    scorer = MAEAnomalyScorer(model, n_mc_passes=args.n_mc_passes,
                              mask_ratio=args.mask_ratio, device=args.device)

    img = np.load(args.image).astype(np.float32)
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"expected (3,H,W), got {img.shape}")
    img_t = torch.from_numpy(img).unsqueeze(0)

    heatmap, image_scores, recon, mask_pixel = scorer.score_with_reconstruction(img_t)
    heatmap_np = heatmap[0].cpu().numpy()
    recon_np = recon[0].cpu().numpy()
    mask_np = mask_pixel[0].cpu().numpy()

    print(f"[score] image-level anomaly score: {image_scores[0].item():.6f}")

    masked_input = build_masked_input(img, mask_np)
    mosaic = make_mosaic(img, masked_input, recon_np, heatmap_np)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mosaic).save(out)
    print(f"[score] mosaic saved → {out}")

    if args.also_overlay:
        overlay = anomaly_overlay(img, heatmap_np, alpha=0.55)
        ov_path = out.with_name(out.stem + "_overlay.png")
        Image.fromarray(overlay).save(ov_path)
        print(f"[score] overlay saved → {ov_path}")


if __name__ == "__main__":
    main()
