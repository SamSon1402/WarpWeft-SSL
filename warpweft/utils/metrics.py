"""Anomaly detection metrics.

Image-level AUROC asks: can we rank anomalous images higher than normal ones?
Pixel-level AUROC asks: within anomalous images, can we localize the defect?
Both are standard reporting metrics on MVTec-AD and similar benchmarks.
"""
from __future__ import annotations
from typing import Sequence

import numpy as np

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
    _HAS_SK = True
except ImportError:
    _HAS_SK = False


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def image_auroc(image_scores: Sequence[float], image_labels: Sequence[int]) -> float:
    """AUROC over a set of image-level (score, label) pairs.

    label = 1 for defect images, 0 for normal.
    """
    scores = _to_numpy(image_scores).ravel()
    labels = _to_numpy(image_labels).ravel()
    if not _HAS_SK:
        return float("nan")
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(heatmaps: np.ndarray, masks: np.ndarray) -> float:
    """AUROC at pixel level. heatmaps: (N,H,W) floats; masks: (N,H,W) ints in {0,1}."""
    heatmaps = _to_numpy(heatmaps).ravel()
    masks = _to_numpy(masks).ravel()
    if not _HAS_SK:
        return float("nan")
    if len(np.unique(masks)) < 2:
        return float("nan")
    return float(roc_auc_score(masks, heatmaps))


def pixel_aupr(heatmaps: np.ndarray, masks: np.ndarray) -> float:
    """Area under PR curve at pixel level."""
    heatmaps = _to_numpy(heatmaps).ravel()
    masks = _to_numpy(masks).ravel()
    if not _HAS_SK:
        return float("nan")
    if len(np.unique(masks)) < 2:
        return float("nan")
    return float(average_precision_score(masks, heatmaps))


def f1_at_threshold(heatmaps: np.ndarray, masks: np.ndarray, threshold: float) -> float:
    """F1 score at a fixed threshold (pixel-level)."""
    heatmaps = _to_numpy(heatmaps).ravel()
    masks = _to_numpy(masks).ravel()
    pred = (heatmaps > threshold).astype(np.int32)
    target = (masks > 0).astype(np.int32)
    tp = int(((pred == 1) & (target == 1)).sum())
    fp = int(((pred == 1) & (target == 0)).sum())
    fn = int(((pred == 0) & (target == 1)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return float(2 * precision * recall / (precision + recall))


def iou_at_threshold(heatmaps: np.ndarray, masks: np.ndarray, threshold: float) -> float:
    """IoU at a fixed threshold (pixel-level, defect class)."""
    heatmaps = _to_numpy(heatmaps).ravel()
    masks = _to_numpy(masks).ravel()
    pred = (heatmaps > threshold).astype(np.int32)
    target = (masks > 0).astype(np.int32)
    inter = int(((pred == 1) & (target == 1)).sum())
    union = int(((pred == 1) | (target == 1)).sum())
    if union == 0:
        return 0.0
    return float(inter / union)
