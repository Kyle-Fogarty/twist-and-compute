# Twist and Compute: The Cost of Pose in 3D Generative Diffusion

**Kyle Fogarty, Jing Yang, Jack Foster, Boqiao Zhang, Cengiz Öztireli**<br>
University of Cambridge

<!-- TODO: add the arXiv link once the paper is announced -->

![Teaser: a rotated input breaks the image-to-3D model; detecting and undoing the rotation before generation recovers the shape.](assets/teaser.png)

This repository provides code to reproduce the experiments in *Twist and Compute*.
We run Hunyuan3D-2 on four versions of each photograph, rotated by 0°, 90°, 180°
and 270°. We then undo the rotation on each generated mesh and measure how much
the 3D output changes. A small rotation predictor corrects the input orientation
before generation, removing most of that variation without modifying the generator.

The setup instructions show how to download the third-party code and model
weights and rebuild the image dataset from Wikimedia Commons. To reproduce
the correction experiments, train the two rotation predictors using the
instructions in [Section 5](#5-training-the-rotation-predictors).

```
twist-and-compute/
├── pose_bias/run_pose_bias.py      # the experiment: prepare → generate → chamfer → ulip → correctors → plot
├── rotation_predictors/
│   ├── predict.py                  # run a rotation classifier on all 4 rotations of every image
│   ├── metrics.py                  # orbit accuracy / consistency + C4 group averaging
│   ├── resnet/                     # ResNet-18 rotation classifier (training + inference)
│   └── equivariant/                # C4-equivariant CNN (escnn) rotation classifier
├── dataset/
│   ├── metadata.csv                # 150 Wikimedia Commons images: source, author, licence
│   ├── crops.csv                   # crop box for each image
│   └── DATASET_GENERATION.md       # how the images were selected
├── scripts/
│   ├── setup_third_party.sh        # clone Hunyuan3D-2 + FlashVDM, download ULIP checkpoint
│   ├── download_dataset.py         # rebuild the dataset from Commons
│   └── run_all.sh                  # everything, end to end (or --smoke)
└── requirements.txt
```

## 1. Installation

Tested on Linux with Python 3.10, CUDA 12.4 and PyTorch 2.5.1 on a single
Quadro RTX 8000 (48 GB).

### 1.1 Fetch third-party code and the ULIP checkpoint

```bash
git clone https://github.com/Kyle-Fogarty/twist-and-compute.git
cd twist-and-compute
bash scripts/setup_third_party.sh
```

The setup script checks out the two repositories and downloads the ULIP
checkpoint at the revisions listed below.

| Path | Source | Pinned to |
|---|---|---|
| `third_party/Hunyuan3D-2` | [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | `f8db630` |
| `third_party/FlashVDM` | [Tencent-Hunyuan/FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM) (its `evaluation/ulip` is the ULIP evaluator) | `38ec214` |
| `checkpoints/ulip/ULIP-1/.../checkpoint_pointbert.pt` | ULIP-1 PointBERT, Hugging Face dataset [`SFXX/ulip`](https://huggingface.co/datasets/SFXX/ulip) | `3f33d96`, checked by SHA-256 |

**Hunyuan3D-2 weights are not downloaded by this script.** The first
`generate` call downloads `tencent/Hunyuan3D-2` (the DiT
`hunyuan3d-dit-v2-0-turbo` and the VAE `hunyuan3d-vae-v2-0-turbo`) from
Hugging Face and caches them in `$HY3DGEN_MODELS`, which defaults to
`~/.cache/hy3dgen`. To keep them elsewhere, set `HY3DGEN_MODELS` first. The
weights are under the
[Tencent Hunyuan Community License](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE);
read it before use.

### 1.2 Python environment

```bash
conda create -n twist python=3.10 -y
conda activate twist

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# Hunyuan3D-2 (shape generation only; the texture extensions are not needed)
pip install -r third_party/Hunyuan3D-2/requirements.txt
pip install -e third_party/Hunyuan3D-2

# Our extra dependencies (keeps NumPy < 2)
pip install -r requirements.txt

# PointNet++ ops used by the ULIP code (compiles CUDA, so nvcc must match your PyTorch CUDA)
pip install --no-build-isolation third_party/FlashVDM/evaluation/ulip/pointnet2_ops-main
```

Check the installation:

```bash
python pose_bias/run_pose_bias.py doctor
```

The installation checks should report `ok`. The two prediction files will show
`MISSING` until you run the prediction commands in [Section 3](#3-full-experiment).

> Use NumPy 1.x for compatibility with `pointnet2_ops` and other extensions
> built against NumPy 1.x. If you see `_ARRAY_API not found` or *"A module that was
> compiled using NumPy 1.x cannot be run in NumPy 2"*, run
> `pip install "numpy<2"`.

### 1.3 Dataset

The images are not redistributed. Rebuild them from Wikimedia Commons:

```bash
python scripts/download_dataset.py
```

This fetches 150 images (50 airplanes, 50 cars, 50 chairs), applies the crops
in `dataset/crops.csv` and writes `dataset/<class>/<name>.jpg`. It takes about
3 minutes.

Each image keeps its original licence (CC0, public domain, CC BY or CC BY-SA).
The author, licence and source URL of every file are in `dataset/metadata.csv`.
If you redistribute the images, credit the authors, and release crops of
CC BY-SA images under CC BY-SA.

The rebuilt images look the same as the ones used in the paper but are not
byte-identical, because JPEG encoding and resampling differ. Expect metrics to
differ slightly from the paper in the last digits. If a Commons file is later
replaced, the script prints a warning naming it.

### 1.4 Rotation predictors

The correction experiments use two orientation classifiers trained on ImageNet.
Train the classifiers using [Section 5](#5-training-the-rotation-predictors), then
save the checkpoints at the paths below.

```
checkpoints/rotation/resnet18_c4.ckpt     # ResNet-18 (timm), ImageNet-pretrained then fine-tuned
checkpoints/rotation/escnn_c4.ckpt        # C4-equivariant CNN (escnn), trained from scratch
```

Only the prediction and correction steps require these checkpoints.

## 2. Quick smoke test

The smoke test generates 12 meshes in a few minutes. It uses one image per
class, four rotations per image and 10 solver steps.

```bash
bash scripts/run_all.sh --smoke
```

Results go to `runs/smoke/metrics/`.

## 3. Full experiment

```bash
bash scripts/run_all.sh
```

Or run it stage by stage. Every stage resumes from where it stopped and checks
that its settings match the existing run:

```bash
R="python pose_bias/run_pose_bias.py"

$R prepare                              # background removal + recentring once, then exact C4 pixel rotations
$R generate   --steps 1,2,4,5,8,10      # 150 images × 4 rotations × 6 step counts = 3,600 meshes
$R chamfer    --steps 1,2,4,5,8,10      # aligned Chamfer and C4-min Chamfer vs. the upright output
$R ulip       --steps 1,2,4,5,8,10      # fixed-reference ULIP + image-rotation control
$R plot                                 # ULIP / Chamfer vs. solver steps

python rotation_predictors/predict.py resnet      --checkpoint checkpoints/rotation/resnet18_c4.ckpt
python rotation_predictors/predict.py equivariant --checkpoint checkpoints/rotation/escnn_c4.ckpt   # escnn env, see 5.2
python rotation_predictors/metrics.py   # predictor accuracy / consistency, incl. group averaging
$R correctors --steps 10                # ULIP and Chamfer after canonicalising the input
```

On an RTX 8000, generation takes 2–5 s per mesh depending on the step count,
about 4 GPU-hours for the full sweep, and writes about 20 GB of meshes. Use `--classes` and `--limit` to
work on a subset.

### Outputs

Everything goes to `runs/hunyuan3d2_turbo_flashvdm/`:

| File | Contents |
|---|---|
| `inputs/<class>/<name>/rot_XXX.png` | Preprocessed 512×512 inputs, exact rotations of each other |
| `meshes/<class>/<name>/rot_XXX_steps_YYY.ply` | Generated meshes |
| `generation_status.jsonl`, `generation_failures.jsonl` | Per-mesh log. At K = 1, some outputs have no surface to extract and are logged as failures. |
| `metrics/chamfer.csv`, `chamfer_summary.csv` | Aligned Chamfer and C4-min Chamfer per sample, with summaries |
| `metrics/ulip.csv`, `ulip_summary.csv` | Fixed-reference ULIP per sample, with bootstrap 95% CIs |
| `metrics/ulip_image_rotation_control.csv` | Control: upright mesh compared against rotated *images* |
| `metrics/orientation_predictors.csv` | Accuracy and orbit consistency of each predictor |
| `metrics/corrected_per_input.csv`, `corrected_summary.csv` | ULIP and Chamfer after canonicalisation |
| `metrics/*_by_steps.{png,pdf}` | Figures |
| `*_config.json` | Exact settings of each stage |

## 4. Protocol details

The settings below define the experimental protocol.

- **Fixed generator.** By default this is Hunyuan3D-2.0 **Turbo**
  (`hunyuan3d-dit-v2-0-turbo`) with the FlashVDM decoder, fp16, guidance 5.0,
  octree resolution 384. It is the accelerated pipeline, not the base
  `hunyuan3d-dit-v2-0` checkpoint. Use `--subfolder` and `--no-flashvdm` to
  change it.
- **Exact rotations.** Background removal and recentring run once, on the
  upright image. The other three inputs are lossless `numpy.rot90` copies.
  Hunyuan's own second recentring is bypassed, so the four inputs differ only
  by rotation.
- **Fixed noise.** Each image gets one seed, `12345 + row index`, which is
  reused for all four rotations and all step counts.
- **Alignment.** Images are rotated counter-clockwise. Each mesh is rotated
  back about the output `z` axis (`--mesh-axis z --mesh-sign -1`).
- **Chamfer.** Each mesh is normalised to the unit sphere independently, 30,000
  surface points are sampled, and the symmetric mean nearest-neighbour distance
  to the upright-input mesh is computed. *C4-min* also minimises over an extra
  0/90/180/270° rotation.
- **ULIP.** ULIP-1 PointBERT, 8,192 points, raw Hunyuan coordinates. Every
  aligned mesh is compared against the embedding of the **same upright
  image**, so ULIP's image encoder never sees a rotated image.
- **Correctors.** A predictor's output picks one of the four meshes that were
  already generated. With the same image and the same noise, canonicalising
  input *k* by predicted rotation *p* gives exactly the mesh for input
  `(k − p) mod 4`, so no extra generation is needed.
- **Group averaging.** The ResNet is applied to all four rotations of an input,
  and the log-probabilities are averaged over the C4 orbit. This makes the
  predictor exactly C4-equivariant without retraining (`rotation_predictors/metrics.py`).
- **K = 1.** Some single-step generations have no zero level set, so Marching
  Cubes cannot extract a mesh. They are logged as failures and are **not**
  replaced. Summaries keep a sample count `n`, so the missing meshes stay
  visible.

## 5. Training the rotation predictors

Both models stream ImageNet-1k from Hugging Face
([`ILSVRC/imagenet-1k`](https://huggingface.co/datasets/ILSVRC/imagenet-1k)).
The dataset is gated: accept its terms and run `huggingface-cli login` first.
Each training image gets a random 0/90/180/270° rotation, and the model is
trained with 4-way cross-entropy. Details are in `*/APPROACH.md`.

Training settings: batch size 32, 5,000 training and 500 validation batches
per epoch, AdamW (lr 1e-3) with ReduceLROnPlateau, 224×224 inputs and ImageNet
normalisation. Validation accuracy levels off well before 500 epochs: the
equivariant CNN stopped improving at about epoch 50.

### 5.1 ResNet-18

```bash
cd rotation_predictors/resnet
python -m src.train            # LightningCLI: 500 epochs; override with e.g. --trainer.max_epochs 100
mkdir -p ../../checkpoints/rotation
cp "$(ls -t lightning_logs/version_*/checkpoints/*.ckpt | head -1)" ../../checkpoints/rotation/resnet18_c4.ckpt
cd ../..
```

The paper uses the final checkpoint of the 500-epoch run.

### 5.2 C4-equivariant CNN

escnn needs NumPy < 2, so use a separate environment:

```bash
conda create -n twist-escnn python=3.10 -y && conda activate twist-escnn
pip install -r rotation_predictors/equivariant/requirements.txt

cd rotation_predictors/equivariant
python -m src.train            # 500 epochs; keeps the best (val loss) and last checkpoints
mkdir -p ../../checkpoints/rotation
cp "$(ls -t lightning_logs/equivariant/version_*/checkpoints/best-*.ckpt | head -1)" ../../checkpoints/rotation/escnn_c4.ckpt
cd ../..
```

The paper uses the checkpoint with the lowest validation loss. Run
`predict.py equivariant` in this environment too. It only needs the prepared
inputs in `runs/`.

## Citation

```bibtex
@article{fogarty2026twist,
  title   = {Twist and Compute: The Cost of Pose in 3D Generative Diffusion},
  author  = {Fogarty, Kyle and Yang, Jing and Foster, Jack and Zhang, Boqiao and {\"O}ztireli, Cengiz},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

This work builds on [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2),
[FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM),
[ULIP](https://github.com/salesforce/ULIP), [escnn](https://github.com/QUVA-Lab/escnn)
and [timm](https://github.com/huggingface/pytorch-image-models). Images are
from [Wikimedia Commons](https://commons.wikimedia.org); see
`dataset/metadata.csv` for per-image credits and licences.
