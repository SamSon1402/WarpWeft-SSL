"""MC-mask anomaly scorer.

Given a trained MAE, score how anomalous each pixel of an input image is by:
    1. Running K forward passes with different random masks.
    2. For each pass, recording per-patch reconstruction error on the
       *masked* patches only (visible patches contribute nothing — they
       were copied through).
    3. Accumulating per-patch errors and the count of times each patch was
       masked. Average error = total / count.
    4. Upsampling the patch-grid heatmap back to pixel resolution.

Why K passes? With mask ratio 0.75 each patch is masked with probability
0.75 per pass. Over K=8 passes ~6 of 8 passes touch each patch in
expectation, with stddev ~1.2. That gives a stable estimate without making
inference horribly expensive.
"""
from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from warpweft.models.mae import MaskedAutoencoderViT
from warpweft.models.patch_utils import patchify


class MAEAnomalyScorer:
    """Wraps a trained MAE for inference-time anomaly scoring."""

    def __init__(
        self,
        model: MaskedAutoencoderViT,
        n_mc_passes: int = 8,
        mask_ratio: float = 0.75,
        smooth_kernel: int = 5,
        upsample_mode: str = "bilinear",
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.n_mc_passes = n_mc_passes
        self.mask_ratio = mask_ratio
        self.smooth_kernel = smooth_kernel
        self.upsample_mode = upsample_mode
        self.device = device

    @torch.no_grad()
    def score(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score a batch of images.

        Args:
            imgs: (B, C, H, W) input
        Returns:
            pixel_heatmap: (B, H, W) per-pixel anomaly score
            image_scores:  (B,)      per-image score (max over heatmap)
        """
        imgs = imgs.to(self.device, non_blocking=True)
        b, c, h, w = imgs.shape
        n = self.model.n_patches
        hp, wp = self.model.h_patches, self.model.w_patches

        # Accumulators (per-patch)
        err_sum = torch.zeros(b, n, device=self.device)
        cnt = torch.zeros(b, n, device=self.device)

        for _ in range(self.n_mc_passes):
            # Encoder + decoder with a fresh random mask
            latent, mask, ids_restore = self.model.forward_encoder(imgs, mask_ratio=self.mask_ratio)
            pred = self.model.forward_decoder(latent, ids_restore)
            # Per-patch raw-pixel MSE
            target = patchify(imgs, self.model.patch_size)
            diff = (pred - target) ** 2
            err = diff.mean(dim=-1)                                # (B, N)
            # Only masked patches contribute
            err_sum = err_sum + err * mask
            cnt = cnt + mask

        # Average error per patch (guard against rare un-masked patches)
        cnt = cnt.clamp(min=1.0)
        patch_score = err_sum / cnt                                # (B, N)

        # Reshape patch scores to grid then upsample
        patch_map = patch_score.view(b, 1, hp, wp)
        pixel_heatmap = F.interpolate(patch_map, size=(h, w), mode=self.upsample_mode, align_corners=False)
        pixel_heatmap = pixel_heatmap.squeeze(1)                   # (B, H, W)

        # Optional median smoothing in pixel space
        if self.smooth_kernel > 1:
            pixel_heatmap = self._median_blur(pixel_heatmap, self.smooth_kernel)

        # Image-level score = high quantile (robust to localized noise)
        image_scores = pixel_heatmap.view(b, -1).quantile(0.999, dim=1)
        return pixel_heatmap, image_scores

    @staticmethod
    def _median_blur(x: torch.Tensor, k: int) -> torch.Tensor:
        """Simple median blur via unfold. x: (B, H, W). k: odd int."""
        if k <= 1:
            return x
        if k % 2 == 0:
            k = k + 1
        pad = k // 2
        b, h, w = x.shape
        x4 = x.unsqueeze(1)                                        # (B, 1, H, W)
        x4 = F.pad(x4, (pad, pad, pad, pad), mode="reflect")
        patches = x4.unfold(2, k, 1).unfold(3, k, 1)               # (B, 1, H, W, k, k)
        med = patches.contiguous().view(b, 1, h, w, k * k).median(dim=-1).values
        return med.squeeze(1)

    @torch.no_grad()
    def score_with_reconstruction(self, imgs: torch.Tensor):
        """Like .score() but also returns one example reconstruction for viz.

        Returns:
            pixel_heatmap:  (B, H, W)
            image_scores:   (B,)
            recon_sample:   (B, C, H, W) — reconstruction from the last MC pass
            mask_sample:    (B, H, W) — binary mask from the last MC pass at pixel scale
        """
        imgs = imgs.to(self.device, non_blocking=True)
        b, c, h, w = imgs.shape
        n = self.model.n_patches
        hp, wp = self.model.h_patches, self.model.w_patches

        err_sum = torch.zeros(b, n, device=self.device)
        cnt = torch.zeros(b, n, device=self.device)

        recon_sample = None
        mask_sample = None
        for k_pass in range(self.n_mc_passes):
            latent, mask, ids_restore = self.model.forward_encoder(imgs, mask_ratio=self.mask_ratio)
            pred = self.model.forward_decoder(latent, ids_restore)
            target = patchify(imgs, self.model.patch_size)
            diff = (pred - target) ** 2
            err = diff.mean(dim=-1)
            err_sum = err_sum + err * mask
            cnt = cnt + mask

            if k_pass == self.n_mc_passes - 1:
                # Build viz recon: replace masked patches with predicted ones
                merged = torch.where(mask.unsqueeze(-1).bool(), pred, target)
                from warpweft.models.patch_utils import unpatchify
                recon_sample = unpatchify(
                    merged, self.model.patch_size, hp, wp, self.model.in_channels
                )
                # Pixel-scale mask
                mask_grid = mask.view(b, 1, hp, wp)
                mask_sample = F.interpolate(mask_grid, size=(h, w), mode="nearest").squeeze(1)

        cnt = cnt.clamp(min=1.0)
        patch_score = err_sum / cnt
        patch_map = patch_score.view(b, 1, hp, wp)
        pixel_heatmap = F.interpolate(patch_map, size=(h, w), mode=self.upsample_mode, align_corners=False)
        pixel_heatmap = pixel_heatmap.squeeze(1)
        if self.smooth_kernel > 1:
            pixel_heatmap = self._median_blur(pixel_heatmap, self.smooth_kernel)
        image_scores = pixel_heatmap.view(b, -1).quantile(0.999, dim=1)
        return pixel_heatmap, image_scores, recon_sample, mask_sample
