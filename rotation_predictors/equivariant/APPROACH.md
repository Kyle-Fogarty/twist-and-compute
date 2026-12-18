# Orientation Correction with a C4-Equivariant CNN

## Overview

This project mirrors `rotation-detection` (same ImageNet-1k streaming setup and 4-way rotation labels) but replaces the standard CNN with a C4-equivariant model built with `escnn`.

The detector predicts one of four orientations:

- 0 degrees
- 90 degrees (CCW)
- 180 degrees
- 270 degrees (CCW)

## Key idea

The symmetry group for right-angle rotations is C4. A C4-equivariant network enforces that rotating the input image by a group element permutes the output logits in a consistent way. This is a strong inductive bias for orientation prediction.

## Data and labels

- Dataset: `ILSVRC/imagenet-1k` (Hugging Face datasets, `streaming=True`)
- Training split for train, validation split for val/test
- On-the-fly random label `k in {0,1,2,3}`
- Apply rotation `k * 90` degrees to the image
- Supervise with cross-entropy on the 4-way label

## Model

- Group: C4 (`rot2dOnR2(N=4)`)
- Input field: 3 trivial representations (RGB channels)
- Hidden layers: steerable `R2Conv + InnerBatchNorm + ReLU` blocks with pointwise pooling
- Output: one regular representation (4 channels), global average pool to 4 logits

## Training

Training API matches the original project:

- `src/train.py` uses `LightningCLI`
- optimizer: AdamW
- scheduler: ReduceLROnPlateau
- default limits: `max_epochs=500`, `limit_train_batches=5000`, `limit_val_batches=500`

## Files

```text
rotation-detection-equivaraint/
├── src/
│   ├── model.py
│   ├── dataset.py
│   └── train.py
├── inference.py
├── requirements.txt
└── APPROACH.md
```
