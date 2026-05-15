"""Smoke tests for WarpWeft-SSL.

Run with:
    python tests/test_model.py
    # or
    pytest tests/

These verify components compose correctly on CPU with small inputs. No GPU required.
"""
from __future__ import annotations
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from warpweft.models.mae import MaskedAutoencoderViT
from warpweft.models.patch_utils import patchify, unpatchify, sincos_pos_embed_2d, random_mask
from warpweft.anomaly.scorer import MAEAnomalyScorer
from warpweft.data.synthetic_fabric import SyntheticFabricGenerator, DEFECT_TYPES
from warpweft.utils.metrics import image_auroc, pixel_auroc, f1_at_threshold


# Small config for fast CPU tests
def small_model() -> MaskedAutoencoderViT:
    return MaskedAutoencoderViT(
        img_size=64,
        patch_size=8,
        in_channels=3,
        encoder_dim=64,
        encoder_depth=2,
        encoder_heads=4,
        decoder_dim=32,
        decoder_depth=1,
        decoder_heads=4,
        mlp_ratio=2.0,
        mask_ratio=0.75,
        norm_pix_loss=True,
    )


def test_patchify_roundtrip():
    x = torch.randn(2, 3, 64, 64)
    p = patchify(x, 8)
    assert p.shape == (2, 64, 192)         # 8x8 = 64 patches; 8*8*3 = 192 dim
    y = unpatchify(p, 8, 8, 8, channels=3)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-5)


def test_sincos_pos_embed():
    pe = sincos_pos_embed_2d(4, 8, 64)
    assert pe.shape == (1, 32, 64)
    assert torch.isfinite(pe).all()


def test_random_mask():
    keep, mask_ids, mask, restore = random_mask(4, 64, 0.75)
    assert keep.shape == (4, 16)
    assert mask_ids.shape == (4, 48)
    assert mask.shape == (4, 64)
    # mask should sum to n_masked = 48
    assert (mask.sum(dim=1) == 48).all()
    # restore should be a permutation
    for i in range(4):
        assert sorted(restore[i].tolist()) == list(range(64))


def test_mae_forward():
    m = small_model()
    x = torch.randn(2, 3, 64, 64)
    loss, pred, mask = m(x)
    assert loss.dim() == 0
    assert torch.isfinite(loss).item()
    # Predict all N patches
    assert pred.shape == (2, 64, 8 * 8 * 3)
    assert mask.shape == (2, 64)
    # Backward pass works
    loss.backward()


def test_mae_reconstruct_helper():
    m = small_model()
    x = torch.randn(2, 3, 64, 64)
    recon, err, mask = m.reconstruct(x)
    assert recon.shape == x.shape
    assert err.shape == (2, 64)
    # Errors only on masked patches
    assert (err * (1 - mask) == 0).all()


def test_mae_param_count():
    m = small_model()
    n = m.num_parameters()
    assert n > 0
    print(f"  small MAE params: {n}")


def test_anomaly_scorer_smoke():
    m = small_model()
    scorer = MAEAnomalyScorer(m, n_mc_passes=3, mask_ratio=0.75, smooth_kernel=3, device="cpu")
    x = torch.randn(2, 3, 64, 64)
    heatmap, image_scores = scorer.score(x)
    assert heatmap.shape == (2, 64, 64)
    assert image_scores.shape == (2,)
    assert torch.isfinite(heatmap).all()
    # Heatmap should be non-negative (squared error)
    assert (heatmap >= 0).all()


def test_anomaly_scorer_with_recon():
    m = small_model()
    scorer = MAEAnomalyScorer(m, n_mc_passes=2, mask_ratio=0.75, smooth_kernel=1, device="cpu")
    x = torch.randn(1, 3, 64, 64)
    hm, img_s, recon, mask_pix = scorer.score_with_reconstruction(x)
    assert hm.shape == (1, 64, 64)
    assert recon.shape == x.shape
    assert mask_pix.shape == (1, 64, 64)


def test_synthetic_fabric_normal():
    gen = SyntheticFabricGenerator(seed=42)
    img = gen.generate_normal_crop(64)
    assert img.shape == (3, 64, 64)
    assert (img >= 0).all() and (img <= 1).all()
    assert img.dtype == np.float32


def test_synthetic_fabric_defect():
    gen = SyntheticFabricGenerator(seed=7)
    img, mask, defects = gen.generate_defect_crop(64, n_defects=2)
    assert img.shape == (3, 64, 64)
    assert mask.shape == (64, 64)
    assert mask.dtype == np.uint8
    assert mask.sum() > 0          # at least one defect pixel
    assert len(defects) == 2


def test_defect_types_present():
    assert "snag" in DEFECT_TYPES
    assert "hole" in DEFECT_TYPES
    assert len(DEFECT_TYPES) == 8


def test_metrics_image_auroc():
    # Perfect separation
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    auc = image_auroc(scores, labels)
    assert auc == 1.0


def test_metrics_pixel_auroc():
    # Trivially-separable pixel-level case
    hm = np.zeros((1, 8, 8))
    hm[0, 0:2, 0:2] = 1.0
    mask = np.zeros((1, 8, 8), dtype=np.uint8)
    mask[0, 0:2, 0:2] = 1
    auc = pixel_auroc(hm, mask)
    assert auc == 1.0


def test_metrics_f1():
    hm = np.zeros((1, 8, 8))
    hm[0, 0:3, 0:3] = 1.0
    mask = np.zeros((1, 8, 8), dtype=np.uint8)
    mask[0, 0:3, 0:3] = 1
    f1 = f1_at_threshold(hm, mask, threshold=0.5)
    assert f1 == 1.0


def test_dataset_roundtrip(tmp_path=None):
    """Generate a tiny dataset, load it through the Dataset class."""
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    normal_dir = tmp_path / "normal"
    defect_dir = tmp_path / "defect"
    normal_dir.mkdir(parents=True, exist_ok=True)
    defect_dir.mkdir(parents=True, exist_ok=True)
    gen = SyntheticFabricGenerator(seed=99)
    for i in range(3):
        np.save(normal_dir / f"img_{i:04d}.npy", gen.generate_normal_crop(64))
    for i in range(2):
        img, mask, _ = gen.generate_defect_crop(64, n_defects=1)
        np.save(defect_dir / f"img_{i:04d}.npy", img)
        np.save(defect_dir / f"img_{i:04d}_mask.npy", mask)

    from warpweft.data.fabric_dataset import NormalFabricDataset, DefectFabricDataset
    nd = NormalFabricDataset(normal_dir, augment=False)
    dd = DefectFabricDataset(defect_dir)
    assert len(nd) == 3
    assert len(dd) == 2
    x = nd[0]
    assert x.shape == (3, 64, 64)
    img, msk = dd[0]
    assert img.shape == (3, 64, 64)
    assert msk.shape == (64, 64)


if __name__ == "__main__":
    failed = 0
    print("[tests] running smoke suite...")
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"  ✓ {name}")
        except Exception as e:
            print(f"  ✗ {name}: {type(e).__name__}: {e}")
            failed += 1
    if failed:
        sys.exit(1)
    print("[tests] all good.")
