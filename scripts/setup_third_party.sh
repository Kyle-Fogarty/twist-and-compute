#!/usr/bin/env bash
# Fetch the third-party code and checkpoints this repository depends on.
# Nothing here is redistributed by this repository; everything is pulled from
# its official source and pinned to the exact revision used for the paper.
#
#   third_party/Hunyuan3D-2   Tencent Hunyuan3D-2 (image-to-3D generator)
#   third_party/FlashVDM      Tencent FlashVDM (ships the ULIP evaluator under evaluation/ulip)
#   checkpoints/ulip/...      ULIP-1 PointBERT checkpoint (865 MB)
#
# Hunyuan3D-2 model weights are NOT downloaded here: the pipeline fetches them
# from Hugging Face (tencent/Hunyuan3D-2) on first use and caches them under
# $HY3DGEN_MODELS (default ~/.cache/hy3dgen).
#
# Usage: bash scripts/setup_third_party.sh [--skip-ulip-checkpoint]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HUNYUAN_REPO=https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git
HUNYUAN_COMMIT=f8db63096c8282cb27354314d896feba5ba6ff8a
FLASHVDM_REPO=https://github.com/Tencent-Hunyuan/FlashVDM.git
FLASHVDM_COMMIT=38ec214412cb0690e804dcd21cfe92e01093e87b

ULIP_HF_REPO=SFXX/ulip                       # Hugging Face *dataset* repo
ULIP_HF_REVISION=3f33d96e6bfec2a793d06acf0df4c591ddd47489
ULIP_FILE=ULIP-1/pretrained_models/ckpt_zero-sho_classification/checkpoint_pointbert.pt
ULIP_SHA256=c4833a0b232a1f500b563f8296668ff8d7d1b88bb53ee175a8635119e5359627

clone_at() {  # clone_at <url> <dir> <commit>
  local url=$1 dir=$2 commit=$3
  if [[ -d "$dir/.git" ]]; then
    echo "[skip] $dir already exists"
  else
    git clone "$url" "$dir"
  fi
  git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || true
  git -C "$dir" checkout --quiet "$commit"
  echo "[ok]   $dir @ ${commit:0:7}"
}

mkdir -p third_party
clone_at "$HUNYUAN_REPO"  third_party/Hunyuan3D-2 "$HUNYUAN_COMMIT"
clone_at "$FLASHVDM_REPO" third_party/FlashVDM    "$FLASHVDM_COMMIT"

if [[ "${1:-}" != "--skip-ulip-checkpoint" ]]; then
  dest="checkpoints/ulip/$ULIP_FILE"
  if [[ -f "$dest" ]]; then
    echo "[skip] $dest already exists"
  else
    mkdir -p "$(dirname "$dest")"
    url="https://huggingface.co/datasets/$ULIP_HF_REPO/resolve/$ULIP_HF_REVISION/$ULIP_FILE"
    echo "downloading ULIP-1 PointBERT checkpoint (865 MB)"
    curl -L --fail --retry 3 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  echo "$ULIP_SHA256  $dest" | sha256sum --check --quiet && echo "[ok]   $dest (sha256 verified)"
fi

echo
echo "Next: install the Python environment (see README, 'Installation'), then"
echo "  python pose_bias/run_pose_bias.py doctor"
