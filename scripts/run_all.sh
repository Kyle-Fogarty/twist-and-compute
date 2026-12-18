#!/usr/bin/env bash
# Run the full experiment end to end in the active Python environment.
#
#   bash scripts/run_all.sh            # all 150 images (3,600 meshes; ~4 GPU-hours on an RTX 8000)
#   bash scripts/run_all.sh --smoke    # one image per class at K=10 (12 meshes)
#
# Assumes scripts/setup_third_party.sh and scripts/download_dataset.py have run,
# The predictor/corrector steps additionally need checkpoints/rotation/*.ckpt,
# which you train yourself (README, section 5); they are skipped if missing.
# Every stage is resumable: re-running skips work that is already done.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN=(python pose_bias/run_pose_bias.py)
STEPS=1,2,4,5,8,10
OUT=(--output runs/hunyuan3d2_turbo_flashvdm)
SEL=()
if [[ "${1:-}" == "--smoke" ]]; then
  STEPS=10
  OUT=(--output runs/smoke)
  SEL=(--limit 1)
fi

"${RUN[@]}" prepare  "${OUT[@]}" ${SEL[@]+"${SEL[@]}"}
"${RUN[@]}" generate "${OUT[@]}" ${SEL[@]+"${SEL[@]}"} --steps "$STEPS"
"${RUN[@]}" chamfer  "${OUT[@]}" ${SEL[@]+"${SEL[@]}"} --steps "$STEPS"
"${RUN[@]}" ulip     "${OUT[@]}" ${SEL[@]+"${SEL[@]}"} --steps "$STEPS" --control-steps 10
"${RUN[@]}" plot     "${OUT[@]}"

if [[ "${1:-}" == "--smoke" ]]; then
  echo "smoke test finished: see runs/smoke/metrics/"
  exit 0
fi

# Rotation predictors -> canonicalisation results (needs all 150 prepared inputs).
if [[ ! -f checkpoints/rotation/resnet18_c4.ckpt ]]; then
  echo "no checkpoints/rotation/resnet18_c4.ckpt: skipping predictor/corrector steps (see README section 5)" >&2
  exit 0
fi
python rotation_predictors/predict.py resnet      --checkpoint checkpoints/rotation/resnet18_c4.ckpt
if python -c "import escnn" 2>/dev/null; then
  python rotation_predictors/predict.py equivariant --checkpoint checkpoints/rotation/escnn_c4.ckpt
else
  echo "escnn not importable in this env: run the equivariant prediction in its own env (see README)" >&2
fi
if [[ ! -f runs/predictions/preds_equivariant.npz ]]; then
  echo "runs/predictions/preds_equivariant.npz missing: run predict.py equivariant in the escnn env," >&2
  echo "then re-run: python rotation_predictors/metrics.py && python pose_bias/run_pose_bias.py correctors --steps 10" >&2
  exit 0
fi
python rotation_predictors/metrics.py
"${RUN[@]}" correctors --steps 10
echo "done: results in runs/hunyuan3d2_turbo_flashvdm/metrics/"
