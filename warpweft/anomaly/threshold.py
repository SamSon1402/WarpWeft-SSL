"""Threshold calibration for anomaly scoring.

In production we don't have access to defect labels for the deployment fabric,
so we calibrate the threshold using *only* the distribution of scores on
normal validation crops. The threshold is a high quantile (e.g. 0.99) of
this distribution, so by construction only ~1% of normal pixels are
flagged — the false-positive rate is controlled.
"""
from __future__ import annotations
from typing import Iterable

import numpy as np
import torch


def calibrate_threshold(
    heatmaps: torch.Tensor | np.ndarray,
    quantile: float = 0.99,
) -> float:
    """Pick a threshold as the `quantile`-th percentile of normal scores.

    Args:
        heatmaps: (N, H, W) anomaly heatmaps from a set of NORMAL images.
        quantile: quantile to pick (default 0.99 → 1% FPR on normals).
    Returns:
        threshold (float)
    """
    if isinstance(heatmaps, torch.Tensor):
        heatmaps = heatmaps.detach().cpu().numpy()
    flat = heatmaps.reshape(-1)
    return float(np.quantile(flat, quantile))


def collect_normal_scores(scorer, loader, device: str = "cuda") -> torch.Tensor:
    """Helper: run the scorer on all normal images in `loader`, concat heatmaps."""
    heatmaps = []
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        with torch.no_grad():
            hm, _ = scorer.score(batch.to(device))
        heatmaps.append(hm.cpu())
    return torch.cat(heatmaps, dim=0)
