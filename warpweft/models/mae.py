"""Masked Autoencoder Vision Transformer (MAE).

Implementation of He et al., "Masked Autoencoders Are Scalable Vision Learners"
(CVPR 2022), adapted for fabric anomaly detection.

Architecture:
    Encoder:
        - Patchify input → linear projection → add positional embedding
        - Random-mask ratio% of patches; encoder sees ONLY visible patches
        - N transformer blocks
    Decoder:
        - Project encoder output to decoder dim
        - Insert learned mask tokens at masked positions
        - Add decoder positional embedding
        - M transformer blocks (M < N)
        - Linear projection back to pixel-patch space
    Loss:
        - MSE on masked patches only, optionally with per-patch normalisation

The asymmetry — strong encoder, lighter decoder — is the core MAE trick.
It saves a ton of compute because the encoder sees only 25% of tokens.
"""
from __future__ import annotations
from typing import Tuple, Optional

import torch
import torch.nn as nn

from warpweft.models.transformer import TransformerBlock
from warpweft.models.patch_utils import patchify, unpatchify, sincos_pos_embed_2d, random_mask


class PatchProj(nn.Module):
    """Conv-based patch projection: (B, C, H, W) → (B, N, dim)."""

    def __init__(self, in_channels: int, patch_size: int, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                             # (B, dim, h, w)
        x = x.flatten(2).transpose(1, 2)             # (B, N, dim)
        return x


class MaskedAutoencoderViT(nn.Module):
    def __init__(
        self,
        img_size: int = 192,
        patch_size: int = 16,
        in_channels: int = 3,
        encoder_dim: int = 384,
        encoder_depth: int = 6,
        encoder_heads: int = 6,
        decoder_dim: int = 192,
        decoder_depth: int = 4,
        decoder_heads: int = 6,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.75,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        assert img_size % patch_size == 0, (
            f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
        )

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss

        self.h_patches = img_size // patch_size
        self.w_patches = img_size // patch_size
        self.n_patches = self.h_patches * self.w_patches

        # ─── Encoder ──────────────────────────────────────────────────────
        self.patch_proj = PatchProj(in_channels, patch_size, encoder_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Fixed sin-cos position embedding (encoder); +1 for CLS
        enc_pos = self._build_pos_embed(encoder_dim)
        self.register_buffer("enc_pos_embed", enc_pos, persistent=False)

        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(encoder_dim, encoder_heads, mlp_ratio=mlp_ratio)
            for _ in range(encoder_depth)
        ])
        self.encoder_norm = nn.LayerNorm(encoder_dim)

        # ─── Decoder ──────────────────────────────────────────────────────
        self.dec_embed = nn.Linear(encoder_dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        dec_pos = self._build_pos_embed(decoder_dim)
        self.register_buffer("dec_pos_embed", dec_pos, persistent=False)

        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(decoder_dim, decoder_heads, mlp_ratio=mlp_ratio)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        # Final projection to pixel-patch space
        self.decoder_head = nn.Linear(decoder_dim, patch_size * patch_size * in_channels, bias=True)

    def _build_pos_embed(self, dim: int) -> torch.Tensor:
        """Build (1, n_patches+1, dim) sin-cos embedding. CLS gets zeros."""
        spatial = sincos_pos_embed_2d(self.h_patches, self.w_patches, dim)
        cls_pe = torch.zeros(1, 1, dim, dtype=spatial.dtype)
        return torch.cat([cls_pe, spatial], dim=1)

    # ─────────────────────────────────────────────────────────────────────
    # Encoder
    # ─────────────────────────────────────────────────────────────────────
    def forward_encoder(
        self,
        x: torch.Tensor,
        mask_ratio: Optional[float] = None,
        ids_keep: Optional[torch.Tensor] = None,
    ):
        """Encode visible patches.

        Args:
            x: (B, C, H, W)
            mask_ratio: if not None, sample a random mask. Ignored if ids_keep given.
            ids_keep: optional pre-computed kept indices (used by anomaly scorer
                to control masking exactly).

        Returns:
            latent: (B, 1+n_keep, encoder_dim)  CLS + visible tokens
            mask:   (B, N) binary mask (1 = masked) — for loss computation
            ids_restore: (B, N) permutation to undo the shuffle
        """
        b = x.shape[0]
        tokens = self.patch_proj(x)                          # (B, N, D)
        # Add positional embedding (skip CLS slot, hence enc_pos_embed[:, 1:])
        tokens = tokens + self.enc_pos_embed[:, 1:, :].to(tokens.dtype)

        # Mask sampling
        if ids_keep is None:
            mask_ratio = mask_ratio if mask_ratio is not None else self.mask_ratio
            ids_keep, ids_mask, mask, ids_restore = random_mask(
                b, self.n_patches, mask_ratio, device=tokens.device
            )
        else:
            # Build mask + ids_restore from given ids_keep
            n_keep = ids_keep.shape[1]
            mask = torch.ones(b, self.n_patches, device=tokens.device)
            mask.scatter_(1, ids_keep, 0)
            # Build ids_restore: position-of-each-original-patch in the
            # [keep, mask] concatenation
            ids_mask = torch.stack([
                torch.tensor([j for j in range(self.n_patches) if j not in ids_keep[i].tolist()],
                             device=tokens.device, dtype=torch.long)
                for i in range(b)
            ])
            ids_shuffle = torch.cat([ids_keep, ids_mask], dim=1)
            ids_restore = ids_shuffle.argsort(dim=1)

        # Gather visible tokens
        gather_idx = ids_keep.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        visible = torch.gather(tokens, dim=1, index=gather_idx)   # (B, n_keep, D)

        # Prepend CLS
        cls = (self.cls_token + self.enc_pos_embed[:, :1, :]).expand(b, -1, -1)
        x_enc = torch.cat([cls, visible], dim=1)

        # Transformer
        for blk in self.encoder_blocks:
            x_enc = blk(x_enc)
        x_enc = self.encoder_norm(x_enc)
        return x_enc, mask, ids_restore

    # ─────────────────────────────────────────────────────────────────────
    # Decoder
    # ─────────────────────────────────────────────────────────────────────
    def forward_decoder(self, latent: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """Decode → predict pixel patches for ALL positions.

        Args:
            latent: (B, 1+n_keep, encoder_dim)
            ids_restore: (B, N)
        Returns:
            pred: (B, N, patch_size*patch_size*C)
        """
        b = latent.shape[0]
        # Drop CLS for the decoder body
        x = self.dec_embed(latent)                              # (B, 1+n_keep, dec_dim)
        cls, vis = x[:, :1, :], x[:, 1:, :]
        n_keep = vis.shape[1]
        n_mask = self.n_patches - n_keep

        # Mask tokens
        mask_tokens = self.mask_token.expand(b, n_mask, -1)
        x_full = torch.cat([vis, mask_tokens], dim=1)           # (B, N, dec_dim)
        # Un-shuffle so positions match the original layout
        gather_idx = ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[-1])
        x_full = torch.gather(x_full, dim=1, index=gather_idx)

        # Add decoder positional embedding
        x_full = x_full + self.dec_pos_embed[:, 1:, :].to(x_full.dtype)

        # Re-prepend CLS (with its own position 0)
        cls = cls + self.dec_pos_embed[:, :1, :].to(cls.dtype)
        x = torch.cat([cls, x_full], dim=1)

        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # Drop CLS, project to pixel-patch space
        pred = self.decoder_head(x[:, 1:, :])                   # (B, N, p*p*C)
        return pred

    # ─────────────────────────────────────────────────────────────────────
    # Loss
    # ─────────────────────────────────────────────────────────────────────
    def reconstruction_loss(
        self,
        imgs: torch.Tensor,
        pred: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """MSE loss on masked patches only.

        Args:
            imgs: (B, C, H, W) — input image
            pred: (B, N, p*p*C) — predicted patches
            mask: (B, N) — 1 where masked
        Returns:
            scalar loss
        """
        target = patchify(imgs, self.patch_size)               # (B, N, p*p*C)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) / (var + 1e-6).sqrt()

        diff = (pred - target) ** 2
        diff = diff.mean(dim=-1)                                # (B, N)
        loss = (diff * mask).sum() / mask.sum().clamp(min=1.0)
        return loss

    # ─────────────────────────────────────────────────────────────────────
    # Full forward
    # ─────────────────────────────────────────────────────────────────────
    def forward(self, imgs: torch.Tensor, mask_ratio: Optional[float] = None):
        """Pretraining forward pass.

        Returns:
            loss: scalar
            pred: (B, N, p*p*C)
            mask: (B, N)
        """
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio=mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.reconstruction_loss(imgs, pred, mask)
        return loss, pred, mask

    # ─────────────────────────────────────────────────────────────────────
    # Reconstruction helpers (used by the anomaly scorer)
    # ─────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def reconstruct(self, imgs: torch.Tensor, mask_ratio: Optional[float] = None):
        """Run one masked pass and return the reconstructed image + per-patch error.

        Returns:
            recon: (B, C, H, W) — masked patches replaced with predictions,
                   visible patches kept as the original (typical MAE viz)
            err:   (B, N) — per-patch MSE for masked patches; visible patches set to 0
            mask:  (B, N)
        """
        self.eval()
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio=mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)        # (B, N, p*p*C)

        # Compute per-patch MSE in raw pixel space (no norm_pix here — we want
        # a physical error, not a normalised one, for anomaly scoring).
        target = patchify(imgs, self.patch_size)
        diff = (pred - target) ** 2
        err = diff.mean(dim=-1)                                  # (B, N)
        err = err * mask                                         # only masked patches

        # Build the masked-replaced reconstruction image for viz
        merged = torch.where(mask.unsqueeze(-1).bool(), pred, target)
        recon = unpatchify(merged, self.patch_size, self.h_patches, self.w_patches, self.in_channels)
        return recon, err, mask

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
