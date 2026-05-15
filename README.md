# WarpWeft-SSL

Self-supervised fabric anomaly detection via masked-autoencoder reconstruction. **Zero labels required.**

> Built as an R&D demo for **GoldenEye Smart Vision** (Apollo Plus). The goal: deploy a fabric defect detector on a brand-new material — a collection that has never been inspected before, zero labelled examples — and get it working in minutes.

---

## What this project demonstrates

<img width="1185" height="868" alt="image" src="https://github.com/user-attachments/assets/54e08a7f-623a-46a2-8db2-ca81dbc76eda" />
<img width="1367" height="270" alt="image" src="https://github.com/user-attachments/assets/c98d07dc-73be-46ca-8809-228c960b2ab7" />


Apollo Plus / GoldenEye are explicit about it on their site: they are *the only AI defect-detection solution running fully unsupervised*. Every other vendor in the textile QC space (Cognex, MVTec halcon-based stacks, etc.) needs labels. That is the moat.

WarpWeft-SSL is one concrete way to make good on that promise:

1. **Self-supervised pre-training** — A ViT masked autoencoder (He et al., 2022) is pre-trained on unlabelled fabric crops. The objective is: hide 75% of patches, reconstruct them from the remaining 25%. The model never sees a defect label.
2. **Anomaly scoring at inference** — Defects break the learned weave statistics, so the model cannot reconstruct them well. We mask the input *at inference too*, several times with different random masks, and average per-patch reconstruction error. High error → anomaly.
3. **No fine-tuning needed for new fabrics** — A model pre-trained on a diverse fabric corpus generalises to new collections out of the box. For best results, a few minutes of "warm-up" pre-training on the new fabric's normal crops is enough.

The model in this repo follows the standard MAE recipe (asymmetric encoder/decoder, encoder sees only visible patches) and adds a Monte-Carlo masked-reconstruction anomaly scorer on top.

---

## Repository layout

```
warpweft-ssl/
├── warpweft/                       # package
│   ├── models/
│   │   ├── transformer.py          # standard transformer blocks
│   │   ├── patch_utils.py          # patchify/unpatchify + 2D sincos pos embed
│   │   └── mae.py                  # MaskedAutoencoderViT
│   ├── data/
│   │   ├── synthetic_fabric.py     # procedural fabric + defect generator
│   │   └── fabric_dataset.py       # normal (SSL) + labelled (eval) datasets
│   ├── anomaly/
│   │   ├── scorer.py               # MC-mask anomaly scoring
│   │   └── threshold.py            # threshold calibration on a validation set
│   └── utils/
│       ├── metrics.py              # AUROC, AUPR, IoU at threshold, F1
│       └── visualization.py        # 4-panel mosaic (orig | masked | recon | heatmap)
├── scripts/
│   ├── generate_synthetic_data.py  # build normal + defect splits
│   ├── pretrain_ssl.py             # MAE self-supervised pretraining
│   ├── evaluate_anomaly.py         # run scorer on defect set, compute metrics
│   └── score_image.py              # score a single image, save mosaic
├── notebooks/
│   └── warpweft_demo.ipynb         # Colab-ready end-to-end demo
├── configs/
│   └── default.yaml
├── tests/
│   └── test_model.py
├── requirements.txt
└── setup.py
```

---

## Quick start

### 1. Install

```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Generate a synthetic fabric dataset

```bash
python scripts/generate_synthetic_data.py \
    --output-dir data/synthetic \
    --n-normal 200 \
    --n-defect 40 \
    --img-size 192 192 \
    --defects-per-img 2
```

This creates:
- `data/synthetic/normal/` — 200 unlabelled normal fabric crops (for SSL pretraining)
- `data/synthetic/defect/` — 40 fabric crops with injected defects + ground-truth masks (for anomaly evaluation)

### 3. Self-supervised pretraining

```bash
python scripts/pretrain_ssl.py \
    --data-dir data/synthetic/normal \
    --epochs 20 \
    --batch-size 16 \
    --mask-ratio 0.75 \
    --device cuda
```

No defect labels touched. Loss is MSE reconstruction on masked patches.

### 4. Evaluate anomaly detection

```bash
python scripts/evaluate_anomaly.py \
    --checkpoint runs/latest/best.pt \
    --data-dir data/synthetic/defect \
    --n-mc-passes 8 \
    --device cuda
```

Outputs image-level AUROC, pixel-level AUROC, AUPR, and F1 at the calibrated threshold.

### 5. Score a single image

```bash
python scripts/score_image.py \
    --checkpoint runs/latest/best.pt \
    --image data/synthetic/defect/img_000.npy \
    --output scored/img_000.png
```

Saves a 4-panel mosaic: original | masked input | reconstruction | anomaly heatmap.

---

## How MC-mask anomaly scoring works

```
input image x ─────► [patchify, 12×12 patches]
                              │
                              ▼
              ┌───────────────────────────────────┐
              │  K Monte-Carlo passes             │
              │                                   │
              │  pass 1: mask 75% randomly  ──┐   │
              │  pass 2: mask 75% randomly  ──┤   │
              │  ...                          │   │
              │  pass K: mask 75% randomly  ──┘   │
              │                                   │
              │  for each pass:                   │
              │    encode visible patches         │
              │    decode masked patches          │
              │    error[p] = ‖x[p] − recon[p]‖²  │
              │      only on masked p             │
              │                                   │
              │  per-patch anomaly score =        │
              │    mean over passes that          │
              │    masked patch p                 │
              └───────────────────────────────────┘
                              │
                              ▼
              upsample patch heatmap → pixel-level mask
```

With K=8 random masks at ratio 0.75, every patch is masked in expectation 6 of 8 passes — enough for stable scoring.

---

## Model card

| Component | Spec |
|---|---|
| Architecture | Asymmetric MAE — ViT encoder + lighter ViT decoder |
| Encoder | 6 blocks · dim 384 · 6 heads · ~10 M params |
| Decoder | 4 blocks · dim 192 · 6 heads · ~2 M params |
| Patch size | 16 × 16 px |
| Input size | 192 × 192 px (12 × 12 patches) |
| Mask ratio | 0.75 (training and inference) |
| Loss | MSE on masked patches, optional per-patch normalisation |
| MC passes (inference) | 8 |
| Anomaly score | Per-patch reconstruction MSE, upsampled |

---

## Why these choices

**Why MAE over alternatives?** PatchCore needs labelled defects to calibrate. DRAEM needs synthetic defect injection during training. Autoencoders without masking memorise too well — the decoder just copies the encoder's input. MAE forces the model to *predict* missing structure, which is exactly the right inductive bias for "what should the fabric look like at this location."

**Why MC-mask scoring instead of a single pass?** Single-pass scoring is noisy because the random mask sometimes hides the defect (no error) and sometimes leaves it visible (also no error — the model just copies it). Averaging over K passes with different masks ensures every patch is challenged from multiple angles.

**Why an asymmetric encoder/decoder?** The encoder is the part you want to be strong (it learns the fabric prior). The decoder just needs to be good enough to make reconstruction tractable. Making the decoder lighter saves training time and inference cost without hurting anomaly performance.

---

## Roadmap

- [x] MAE encoder + decoder
- [x] Self-supervised pretraining loop
- [x] MC-mask anomaly scorer
- [x] AUROC / AUPR / F1 evaluation
- [x] Synthetic fabric generator (normal + defect splits)
- [ ] MVTec-AD fine-tune (target: 0.97+ AUROC on fabric categories)
- [ ] Score-map post-processing (morphological smoothing)
- [ ] Online adaptation: short warm-up on a new fabric's normal crops

---

## License

MIT. Built for demonstration purposes — not affiliated with Apollo Plus / GoldenEye Smart Vision.

— S. Manchi, Paris, 2026
