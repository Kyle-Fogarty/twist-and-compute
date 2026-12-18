#!/usr/bin/env python3
"""Run a rotation predictor on all four C4 rotations of every dataset image.

The inputs are the background-removed, recentred upright images written by
``pose_bias/run_pose_bias.py prepare`` (``<run>/inputs/<class>/<name>/rot_000.png``),
so the predictor sees exactly the same pixels as the 3D generator.

Usage::

    python rotation_predictors/predict.py resnet      --checkpoint checkpoints/rotation/resnet18_c4.ckpt
    python rotation_predictors/predict.py equivariant --checkpoint checkpoints/rotation/escnn_c4.ckpt

Writes ``preds_<model>.npz`` containing

    pred  (150, 4) int   pred[i, k] = predicted class for image i rotated by k*90 deg CCW
    probs (150, 4, 4)    softmax over the four rotation classes
    cls   (150,)         'airplane' / 'chair' / 'car'
    names (150,)         image stem, e.g. 'airplanes_001'
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLASS_NAME = {"airplanes": "airplane", "chairs": "chair", "cars": "car"}

# Same preprocessing as the training data modules in resnet/ and equivariant/.
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model(which: str, checkpoint: Path) -> torch.nn.Module:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    if which == "resnet":
        import timm

        model = timm.create_model(ckpt["hyper_parameters"]["model_name"], pretrained=False, num_classes=4)
    else:
        sys.path.insert(0, str(HERE / "equivariant"))
        from src.model import C4EquivariantBackbone

        model = C4EquivariantBackbone()
    model.load_state_dict(state)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("resnet", "equivariant"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "hunyuan3d2_turbo_flashvdm",
                        help="pose-bias run directory whose prepared inputs are used")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "predictions")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, args.checkpoint).to(device)

    with (args.dataset / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = [Path(r["filename"]).stem for r in rows]
    cls = np.array([CLASS_NAME[r["class"]] for r in rows])

    batch = []
    for name, category in zip(names, cls):
        path = args.run / "inputs" / category / name / "rot_000.png"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run `run_pose_bias.py prepare` first")
        # The RGB channels are already composited on white by the prepare stage.
        image = Image.open(path).convert("RGB")
        # PIL rotate is CCW, matching the training labels (class k = k*90 deg CCW).
        batch += [TRANSFORM(image.rotate(90 * k, expand=True)) for k in range(4)]
    x = torch.stack(batch).to(device)

    with torch.no_grad():
        logits = torch.cat([model(xb) for xb in x.split(args.batch_size)])
    probs = torch.softmax(logits, 1).cpu().numpy().reshape(len(names), 4, 4)
    pred = probs.argmax(-1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"preds_{args.model}.npz"
    np.savez(out, pred=pred, probs=probs, cls=cls, names=np.array(names))
    print(f"{args.model}: wrote {out}, pred shape {pred.shape}")


if __name__ == "__main__":
    main()
