"""Visualization utilities.

`make_mosaic` builds the classic MAE 4-panel layout:
    [ original | masked input | reconstruction | anomaly heatmap ]
which is the same layout used in the HTML demo for WarpWeft-SSL.
"""
from __future__ import annotations
import numpy as np


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """(3,H,W) float in [0,1]  →  (H,W,3) uint8."""
    if img.ndim == 3 and img.shape[0] == 3:
        img = img.transpose(1, 2, 0)
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def _heatmap_to_rgb(hm: np.ndarray) -> np.ndarray:
    """Magma-like colormap for an anomaly heatmap. (H,W) → (H,W,3) uint8."""
    hm = (hm - hm.min()) / max(hm.max() - hm.min(), 1e-8)
    # Simple magenta→amber→white ramp
    r = np.clip(0.10 + 1.4 * hm, 0, 1)
    g = np.clip(0.05 + 0.9 * hm ** 1.8, 0, 1)
    b = np.clip(0.30 - 0.3 * hm + 0.5 * hm ** 3, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def anomaly_overlay(img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Overlay the heatmap on the image. img: (3,H,W) or (H,W,3); heatmap: (H,W)."""
    base = _to_uint8(img).astype(np.float32)
    hm_rgb = _heatmap_to_rgb(heatmap).astype(np.float32)
    norm_hm = (heatmap - heatmap.min()) / max(heatmap.max() - heatmap.min(), 1e-8)
    a = (alpha * norm_hm)[..., None]
    out = base * (1 - a) + hm_rgb * a
    return out.astype(np.uint8)


def make_mosaic(
    original: np.ndarray,
    masked_input: np.ndarray,
    reconstruction: np.ndarray,
    heatmap: np.ndarray,
    gap: int = 4,
    label: bool = False,
) -> np.ndarray:
    """Build the 4-panel mosaic. All image inputs as (3,H,W) float in [0,1].
    heatmap as (H,W) float.

    Returns:
        mosaic: (H, 4W + 3*gap, 3) uint8
    """
    panels = [
        _to_uint8(original),
        _to_uint8(masked_input),
        _to_uint8(reconstruction),
        _heatmap_to_rgb(heatmap),
    ]
    h, w, _ = panels[0].shape
    bg = np.full((h, gap, 3), 240, dtype=np.uint8)
    mosaic = panels[0]
    for p in panels[1:]:
        mosaic = np.concatenate([mosaic, bg, p], axis=1)
    return mosaic


def build_masked_input(original: np.ndarray, mask_pixel: np.ndarray) -> np.ndarray:
    """Replace masked-out pixels with a neutral grey for visualization.

    Args:
        original: (3,H,W) float in [0,1]
        mask_pixel: (H,W) — 1 where masked, 0 where visible
    Returns:
        (3,H,W) float in [0,1]
    """
    grey = np.full_like(original, 0.5)
    m = mask_pixel[None].astype(np.float32)
    return original * (1 - m) + grey * m
