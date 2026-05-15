"""Patch utilities for the MAE.

`patchify` reshapes an image into a sequence of flat patch vectors so we can
compute reconstruction loss in patch-space. `unpatchify` is the inverse.

The 2D sin-cos positional embedding is used for both encoder and decoder
position tokens. It is *not* learned — fixed sinusoidal embeddings work
just as well as learned ones for MAE and have one fewer thing to tune.
"""
from __future__ import annotations
import torch
from einops import rearrange


def patchify(imgs: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(B, C, H, W) → (B, N, patch_size*patch_size*C) sequence of flat patches."""
    b, c, h, w = imgs.shape
    assert h % patch_size == 0 and w % patch_size == 0, (
        f"image {h}×{w} not divisible by patch size {patch_size}"
    )
    x = rearrange(imgs, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=patch_size, p2=patch_size)
    return x


def unpatchify(patches: torch.Tensor, patch_size: int, h_patches: int, w_patches: int, channels: int = 3) -> torch.Tensor:
    """Inverse of patchify. (B, N, p*p*C) → (B, C, h_patches*p, w_patches*p)."""
    x = rearrange(
        patches,
        "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
        h=h_patches, w=w_patches, p1=patch_size, p2=patch_size, c=channels,
    )
    return x


def sincos_pos_embed_2d(h: int, w: int, dim: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """2D sin-cos positional embedding. Returns (1, h*w, dim)."""
    assert dim % 4 == 0, f"dim must be divisible by 4, got {dim}"
    quarter = dim // 4
    if device is None:
        device = torch.device("cpu")
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / quarter
    omega = 1.0 / (10000 ** omega)
    out_y = yy.flatten()[:, None] * omega[None, :]
    out_x = xx.flatten()[:, None] * omega[None, :]
    emb = torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=1)
    return emb[None, :, :].to(dtype)


def random_mask(batch_size: int, n_patches: int, mask_ratio: float, device=None, generator: torch.Generator = None):
    """Sample a per-image random mask.

    Returns:
        ids_keep: (B, n_keep) indices of visible patches (sorted ascending)
        ids_mask: (B, n_mask) indices of masked patches (sorted ascending)
        mask:     (B, N) binary tensor — 1 where masked, 0 where visible
        ids_restore: (B, N) permutation that undoes the shuffle
    """
    if device is None:
        device = torch.device("cpu")
    n_keep = int(n_patches * (1.0 - mask_ratio))
    # Random shuffle of patch indices
    if generator is not None:
        noise = torch.rand(batch_size, n_patches, device=device, generator=generator)
    else:
        noise = torch.rand(batch_size, n_patches, device=device)
    ids_shuffle = noise.argsort(dim=1)
    ids_restore = ids_shuffle.argsort(dim=1)

    ids_keep = ids_shuffle[:, :n_keep]
    ids_mask = ids_shuffle[:, n_keep:]

    # Sort kept/masked indices for stable order (purely cosmetic; not required)
    ids_keep_sorted, _ = ids_keep.sort(dim=1)
    ids_mask_sorted, _ = ids_mask.sort(dim=1)

    mask = torch.ones(batch_size, n_patches, device=device)
    mask.scatter_(1, ids_keep, 0)   # 1 = masked, 0 = visible

    return ids_keep_sorted, ids_mask_sorted, mask, ids_restore
