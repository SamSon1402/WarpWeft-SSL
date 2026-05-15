"""Generate a synthetic fabric dataset for SSL training and anomaly evaluation.

Creates two splits:
  data_root/normal/          unlabelled normal fabric crops for SSL
  data_root/defect/          fabric crops with injected defects + masks

Usage:
    python scripts/generate_synthetic_data.py \\
        --output-dir data/synthetic \\
        --n-normal 200 --n-defect 40 --img-size 192 192 --defects-per-img 2
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np

from warpweft.data.synthetic_fabric import SyntheticFabricGenerator, FabricStyle


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default="data/synthetic")
    p.add_argument("--n-normal", type=int, default=200, help="number of normal SSL crops")
    p.add_argument("--n-defect", type=int, default=40, help="number of defect eval crops")
    p.add_argument("--img-size", type=int, nargs=2, default=[192, 192], help="(H, W) crop size — must be square")
    p.add_argument("--defects-per-img", type=int, default=2, help="defects per defect crop")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    if args.img_size[0] != args.img_size[1]:
        print(f"[warn] non-square crops requested ({args.img_size}); MAE expects square. Using H={args.img_size[0]} for both.")
    size = int(args.img_size[0])

    root = Path(args.output_dir)
    normal_dir = root / "normal"
    defect_dir = root / "defect"
    normal_dir.mkdir(parents=True, exist_ok=True)
    defect_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    print(f"[gen] generating {args.n_normal} normal crops into {normal_dir}")
    t0 = time.time()
    for i in range(args.n_normal):
        gen = SyntheticFabricGenerator(seed=int(rng.integers(0, 2**31)))
        img = gen.generate_normal_crop(size)
        np.save(normal_dir / f"img_{i:04d}.npy", img)
        if (i + 1) % 50 == 0 or i == args.n_normal - 1:
            print(f"  normal · {i+1}/{args.n_normal}")
    print(f"[gen] normal split done in {time.time()-t0:.1f}s")

    print(f"[gen] generating {args.n_defect} defect crops into {defect_dir}")
    t0 = time.time()
    summary = []
    for i in range(args.n_defect):
        gen = SyntheticFabricGenerator(seed=int(rng.integers(0, 2**31)))
        img, mask, defects = gen.generate_defect_crop(size, n_defects=args.defects_per_img)
        np.save(defect_dir / f"img_{i:04d}.npy", img)
        np.save(defect_dir / f"img_{i:04d}_mask.npy", mask)
        summary.append({"idx": i, "n_defects": len(defects), "defects": defects})
        if (i + 1) % 10 == 0 or i == args.n_defect - 1:
            print(f"  defect · {i+1}/{args.n_defect}")
    print(f"[gen] defect split done in {time.time()-t0:.1f}s")

    with open(root / "_summary.json", "w") as f:
        json.dump({
            "n_normal": args.n_normal,
            "n_defect": args.n_defect,
            "img_size": size,
            "defects_per_img": args.defects_per_img,
            "defect_summary": summary,
        }, f, indent=2, default=lambda x: int(x) if hasattr(x, "item") else str(x))
    print(f"[gen] summary saved to {root / '_summary.json'}")


if __name__ == "__main__":
    main()
