# Orientation Correction for Image-Conditioned 3D Generation

## Overview

We present a lightweight, modular pre-processing step that detects and corrects the orientation of input images before they are passed to an image-conditioned 3D generative model (Hunyuan3D). The approach exploits the observation that large generative models trained predominantly on canonically oriented images fail catastrophically on rotated inputs, while the task of *detecting* rotation is trivially solvable by a small convolutional network.

---

## Motivation

State-of-the-art image-to-3D pipelines such as Hunyuan3D are trained on internet-scale image datasets in which objects are overwhelmingly depicted in their upright, gravity-aligned orientation. This **canonical-view prior** bakes a distributional bias into the generative backbone: when presented with a rotated input image, the model produces geometrically distorted or entirely incorrect 3D reconstructions. Crucially, modifying or retraining the 2.8B-parameter generative model to handle arbitrary orientations would be prohibitively expensive. Instead, we observe that the same statistical regularity that causes the failure also makes it trivially detectable—and therefore correctable—by a small auxiliary network.

---

## Method

### The Orientation Classifier

We train a lightweight CNN to classify the orientation of an input image into one of four discrete rotation classes:

$$r^* = \arg\max_k \, z_k(I), \quad r^* \in \{0°, 90°, 180°, 270°\}$$

where $\mathbf{z}(I) \in \mathbb{R}^4$ are the logits produced by the network.

**Architecture.** We use a ResNet-18 backbone (approximately 11.2M parameters) initialised with ImageNet-pretrained weights, sourced via the `timm` library. The final fully connected layer is replaced with a 4-class output head. No additional architectural modifications are made—the pretrained feature hierarchy is sufficient for this task.

**Training data.** The classifier is trained on the ImageNet-1k dataset (ILSVRC 2012), comprising 1.28M training images across 1,000 object categories. At training time, each image is randomly assigned one of the four rotation classes with equal probability. The corresponding rotation ($0°$, $90°$, $180°$, or $270°$ counter-clockwise) is applied via PIL, and the rotated image along with its rotation index serves as a training example. This on-the-fly augmentation strategy provides effectively unlimited training data diversity from a fixed image corpus.

**Preprocessing.** Input images are resized to $224 \times 224$ pixels using bicubic interpolation, converted to tensors, and normalised with the standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

**Training procedure.** The model is trained using PyTorch Lightning with the following configuration:

| Hyperparameter       | Value                            |
|----------------------|----------------------------------|
| Optimiser            | AdamW                            |
| Learning rate        | $1 \times 10^{-3}$              |
| Loss function        | Cross-entropy                    |
| LR scheduler         | ReduceLROnPlateau (patience=2, factor=0.1) |
| Batch size           | 32                               |
| Training batches/epoch | 5,000                          |
| Validation batches/epoch | 500                          |
| Max epochs           | 500                              |

The training and validation datasets are streamed directly from HuggingFace Datasets using `streaming=True` to avoid downloading the full ImageNet corpus. A shuffle buffer of 1,000 samples provides stochastic ordering of training examples.

### The Corrective Pipeline

At inference time, the pipeline operates in three stages:

1. **Orientation detection.** The input image $I$ is passed through the trained orientation classifier, which produces logits $\mathbf{z}(I) \in \mathbb{R}^4$ and predicts the rotation class $r^* = \arg\max_k z_k(I)$.

2. **Inverse rotation.** The inverse rotation $-r^*$ is applied to re-canonicalise the image:
   $$I_{\text{canonical}} = \text{Rotate}(I, -r^*)$$

3. **3D generation.** The re-canonicalised image $I_{\text{canonical}}$ is passed to the unmodified Hunyuan3D model for 3D mesh generation.

This process adds negligible computational overhead—a single forward pass through a ResNet-18 followed by a PIL rotation—and requires **no modification** to the generative backbone.

### Why Does a Simple CNN Suffice?

The effectiveness of an 11.2M-parameter CNN in correcting the failures of a 2.8B-parameter model reveals a fundamental **task asymmetry** between orientation detection and 3D generation:

- **The orientation classifier solves a strictly easier problem.** To classify an image as rotated by $90°$, the network needs only to identify *any single reliable orientation cue*—a horizontal text string, an upright figure, a gravity-aligned piece of furniture, or a well-defined horizon line. Natural images are saturated with such cues, and they are low-level, redundant, and robust.

- **The generative model solves a fundamentally harder problem.** It must understand the *complete 3D geometry* of the depicted object, infer its surface structure, and decode it into a topologically consistent mesh. This demands orders of magnitude more geometric reasoning.

- **The bootstrap argument.** The same statistical regularity—that objects are overwhelmingly depicted in their canonical, gravity-aligned orientation—simultaneously (i) causes the generative pipeline to develop a canonical-view bias, and (ii) makes that bias trivially detectable by a small classifier. The corrector does not solve a hard problem; it exploits a strong distributional prior to undo the damage that the same prior caused.

---

## Implementation Details

The implementation is structured as follows:

```
rotation-detection/
├── src/
│   ├── model.py       # OrientationClassifier (PyTorch Lightning module)
│   ├── dataset.py     # OrientationDataModule (ImageNet-1k streaming)
│   └── train.py       # Training entry point (LightningCLI)
├── inference.py        # Single-image prediction and rotation testing
├── requirements.txt    # Dependencies
└── lightning_logs/     # Training checkpoints and logs
```

**Key dependencies:** PyTorch, PyTorch Lightning, `timm` (for pretrained backbone), HuggingFace `datasets` (for ImageNet streaming), `torchvision` (for transforms).

**Inference API.** At inference time, the orientation is predicted via:

```python
from src.model import OrientationClassifier

model = OrientationClassifier.load_from_checkpoint(checkpoint_path)
model.eval()

logits = model(input_tensor)         # [B, 4]
pred_idx = torch.argmax(logits, 1)   # predicted rotation class
```

The predicted class maps to a rotation angle: `{0: 0°, 1: 90°, 2: 180°, 3: 270°}`. The inverse rotation is applied before passing the image to the downstream 3D model.

---

## Summary

Our approach demonstrates that a distributional bias in a large-scale generative model can be diagnosed and corrected by a modular, lightweight pre-processing step. The orientation corrector adds minimal latency, requires no retraining of the generative backbone, and leverages the same canonical-view prior that causes the failure in the first place. This yields a compact theoretical account: the prior simultaneously creates the problem and makes it trivially solvable.
