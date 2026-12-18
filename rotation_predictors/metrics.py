#!/usr/bin/env python3
"""Orbit metrics for the plain ResNet, the C4-equivariant CNN, and ResNet + C4 group averaging.

Group averaging (symmetrisation): for image i, copy k votes for the original image's
rotation r through P[i, k, (r + k) % 4]; average log-probs over k, take argmax r, and
predict (r + k) % 4 for copy k. Exactly C4-equivariant by construction, no retraining.

Usage::

    python rotation_predictors/metrics.py                          # reads runs/predictions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
K = np.arange(4)


def group_average(probs: np.ndarray) -> np.ndarray:
    scores = np.stack([np.log(probs[:, K, (r + K) % 4] + 1e-12).mean(1) for r in range(4)], 1)
    return (scores.argmax(1)[:, None] + K) % 4


def table(name: str, pred: np.ndarray, cls: np.ndarray):
    correct = pred == K
    offset = (pred - K) % 4  # implied rotation of the original image
    consistent = (offset == offset[:, :1]).all(axis=1)
    print(f"== {name}   (class  acc_orbit  acc_0deg  orbit_consistency)")
    for c in ["airplane", "chair", "car", None]:
        m = np.ones(len(pred), bool) if c is None else (cls == c)
        print(c or "all",
              f"{100 * correct[m].mean():.0f}%",
              f"{100 * correct[m, 0].mean():.0f}%",
              f"{100 * consistent[m].mean():.0f}%")
    print()
    return correct, consistent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=ROOT / "runs" / "predictions",
                        help="directory containing preds_resnet.npz and preds_equivariant.npz")
    args = parser.parse_args()

    res = np.load(args.predictions / "preds_resnet.npz")
    eqv = np.load(args.predictions / "preds_equivariant.npz")
    cls = res["cls"]
    assert (res["names"] == eqv["names"]).all()

    c_res, k_res = table("resnet", res["pred"], cls)
    table("equivariant", eqv["pred"], cls)
    c_ga, k_ga = table("resnet + group averaging", group_average(res["probs"]), cls)

    # Paired bootstrap over images (the 4 copies of an image are not independent).
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(cls), size=(10000, len(cls)))
    for label, a, b in [("orbit accuracy", c_ga.mean(1), c_res.mean(1)),
                        ("orbit consistency", k_ga.astype(float), k_res.astype(float))]:
        diff = 100 * (a[idx].mean(1) - b[idx].mean(1))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"group-avg minus resnet, {label}: {100 * (a.mean() - b.mean()):+.1f} pts  "
              f"95% CI [{lo:+.1f}, {hi:+.1f}]")
    print("images where group averaging fixes / breaks the upright prediction:",
          int((c_ga[:, 0] & ~c_res[:, 0]).sum()), "/", int((~c_ga[:, 0] & c_res[:, 0]).sum()))


if __name__ == "__main__":
    main()
