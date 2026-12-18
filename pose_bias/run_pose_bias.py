#!/usr/bin/env python3
"""Reproduce the C4 pose-bias and input-canonicalisation experiments.

The command is deliberately split into resumable stages because Hunyuan3D and
ULIP commonly live in different conda environments::

    run_pose_bias.py doctor
    run_pose_bias.py prepare
    run_pose_bias.py generate
    run_pose_bias.py chamfer
    run_pose_bias.py ulip
    run_pose_bias.py correctors
    run_pose_bias.py plot

Default paths assume the repository layout created by
``scripts/setup_third_party.sh`` (Hunyuan3D-2 and FlashVDM under
``third_party/``, the ULIP checkpoint under ``checkpoints/``).  Every path can
be overridden on the command line.

All image rotations are exact C4 pixel permutations.  One noise seed is used
per source image and reset for every angle and solver-step count, so sampling
noise is held fixed within an orbit and across the solver-step ablation.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


SCRIPT = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT.parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "dataset"
DEFAULT_HUNYUAN = PROJECT_ROOT / "third_party" / "Hunyuan3D-2"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "hunyuan3d2_turbo_flashvdm"
DEFAULT_ULIP_ROOT = PROJECT_ROOT / "third_party" / "FlashVDM" / "evaluation" / "ulip"
DEFAULT_ULIP_CHECKPOINT = (PROJECT_ROOT / "checkpoints" / "ulip" / "ULIP-1" / "pretrained_models"
                           / "ckpt_zero-sho_classification" / "checkpoint_pointbert.pt")
DEFAULT_RESNET_PREDICTIONS = PROJECT_ROOT / "runs" / "predictions" / "preds_resnet.npz"
DEFAULT_EQUIVARIANT_PREDICTIONS = PROJECT_ROOT / "runs" / "predictions" / "preds_equivariant.npz"
ANGLES = (0, 90, 180, 270)
ANGLE_TO_K = {angle: k for k, angle in enumerate(ANGLES)}
CLASS_ALIASES = {
    "airplane": "airplane",
    "airplanes": "airplane",
    "chair": "chair",
    "chairs": "chair",
    "car": "car",
    "cars": "car",
}


@dataclass(frozen=True)
class Item:
    index: int
    category: str
    name: str
    path: Path


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def parse_int_list(value: str) -> tuple[int, ...]:
    values = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    if not values or any(x < 1 for x in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_angles(value: str) -> tuple[int, ...]:
    values = tuple(int(x.strip()) for x in value.split(",") if x.strip())
    if not values or any(x not in ANGLES for x in values):
        raise argparse.ArgumentTypeError("angles must be drawn from 0,90,180,270")
    return values


def normalise_category(value: str) -> str:
    try:
        return CLASS_ALIASES[value.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown category {value!r}") from exc


def read_items(dataset: Path, classes: Sequence[str] | None = None, limit: int | None = None) -> list[Item]:
    metadata = dataset / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {metadata}")
    wanted = {normalise_category(c) for c in classes} if classes else None
    items: list[Item] = []
    with metadata.open(newline="", encoding="utf-8") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            category = normalise_category(row["class"])
            if wanted is not None and category not in wanted:
                continue
            path = dataset / row["filename"]
            if not path.is_file():
                raise FileNotFoundError(f"image listed in metadata is missing: {path}")
            items.append(Item(row_index, category, path.stem, path))
    if limit is not None:
        counts: Counter[str] = Counter()
        selected = []
        for item in items:
            if counts[item.category] < limit:
                selected.append(item)
                counts[item.category] += 1
        items = selected
    return items


def preprocessed_path(output: Path, item: Item, angle: int) -> Path:
    return output / "inputs" / item.category / item.name / f"rot_{angle:03d}.png"


def mesh_path(output: Path, item: Item, angle: int, steps: int) -> Path:
    return output / "meshes" / item.category / item.name / f"rot_{angle:03d}_steps_{steps:03d}.ply"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def guard_protocol(path: Path, protocol: dict, overwrite: bool, stage: str) -> None:
    """Prevent resumable stages from silently mixing incompatible settings."""
    if path.is_file() and not overwrite:
        with path.open(encoding="utf-8") as handle:
            previous = json.load(handle)
        differences = {
            key: (previous.get(key), value)
            for key, value in protocol.items()
            if previous.get(key) != value
        }
        if differences:
            formatted = ", ".join(f"{key}: {old!r} -> {new!r}" for key, (old, new) in differences.items())
            raise RuntimeError(
                f"{stage} settings differ from the existing run ({formatted}). "
                "Use a different --output directory, or --overwrite intentionally."
            )
    write_json_atomic(path, protocol)


def append_jsonl(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def add_hunyuan_source(path: Path) -> None:
    if not (path / "hy3dgen").is_dir():
        raise FileNotFoundError(f"Hunyuan source tree not found: {path}")
    value = str(path.resolve())
    if value not in sys.path:
        sys.path.insert(0, value)


def command_doctor(args: argparse.Namespace) -> None:
    items = read_items(args.dataset)
    counts = Counter(item.category for item in items)
    print(f"dataset: {args.dataset} ({len(items)} images; {dict(sorted(counts.items()))})")
    print(f"Hunyuan source: {args.hunyuan} ({'ok' if (args.hunyuan / 'hy3dgen').is_dir() else 'MISSING'})")
    print(f"output: {args.output}")
    print(f"python: {sys.executable} ({platform.python_version()})")
    try:
        import torch
        import numpy

        print(f"torch: {torch.__version__}")
        print(f"numpy: {numpy.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch: unavailable ({exc})")
    try:
        add_hunyuan_source(args.hunyuan)
        import hy3dgen  # noqa: F401

        print("hy3dgen import: ok")
    except Exception as exc:
        print(f"hy3dgen import: FAILED ({exc})")
    print(f"ULIP source: {args.ulip_root or '(not supplied)'}")
    if args.ulip_root:
        print(f"ULIP source status: {'ok' if (args.ulip_root / 'ULIP/models/ULIP_models.py').is_file() else 'MISSING'}")
    print(f"ULIP checkpoint: {args.ulip_checkpoint or '(not supplied)'}")
    if args.ulip_checkpoint:
        print(f"ULIP checkpoint status: {'ok' if args.ulip_checkpoint.is_file() else 'MISSING'}")
    for label, path in (("ResNet predictions", args.resnet_predictions),
                        ("equivariant predictions", args.equivariant_predictions)):
        print(f"{label}: {path or '(not supplied)'}"
              + (f" ({'ok' if path.is_file() else 'MISSING'})" if path else ""))


def command_prepare(args: argparse.Namespace) -> None:
    """Remove the background once, recenter once, then form exact C4 copies."""
    # Some of the available conda environments are read-only.  Numba otherwise
    # tries to place pymatting's JIT cache beside the installed package.
    os.environ.setdefault("NUMBA_CACHE_DIR", str((args.output / "cache" / "numba").resolve()))
    protocol = {
        "dataset": str(args.dataset.resolve()),
        "hunyuan_source": str(args.hunyuan.resolve()),
        "image_size": args.image_size,
        "border_ratio": args.border_ratio,
        "order": "background removal -> recenter -> exact C4 rotation",
    }
    guard_protocol(args.output / "preprocessing_config.json", protocol, args.overwrite, "preprocessing")
    add_hunyuan_source(args.hunyuan)
    from PIL import Image
    from hy3dgen.shapegen.preprocessors import ImageProcessorV2

    items = read_items(args.dataset, args.classes, args.limit)
    remover = None
    for number, item in enumerate(items, 1):
        paths = [preprocessed_path(args.output, item, angle) for angle in ANGLES]
        if all(path.is_file() for path in paths) and not args.overwrite:
            print(f"[{number}/{len(items)}] skip {item.category}/{item.name}")
            continue
        print(f"[{number}/{len(items)}] prepare {item.category}/{item.name}")
        if remover is None:
            from hy3dgen.rembg import BackgroundRemover

            remover = BackgroundRemover()
        rgba = remover(Image.open(item.path).convert("RGB")).convert("RGBA")
        rgb, mask = ImageProcessorV2.recenter(np.asarray(rgba), border_ratio=args.border_ratio)
        if rgb.shape[:2] != (args.image_size, args.image_size):
            import cv2

            rgb = cv2.resize(rgb, (args.image_size, args.image_size), interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, (args.image_size, args.image_size), interpolation=cv2.INTER_NEAREST)
        upright = np.concatenate([rgb, mask[..., None]], axis=-1).astype(np.uint8)
        for angle, k in ANGLE_TO_K.items():
            rotated = np.ascontiguousarray(np.rot90(upright, k=k))
            path = preprocessed_path(args.output, item, angle)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rotated, mode="RGBA").save(path)
        base = np.asarray(Image.open(paths[0]).convert("RGBA"))
        for angle, k in ANGLE_TO_K.items():
            actual = np.asarray(Image.open(paths[k]).convert("RGBA"))
            if not np.array_equal(actual, np.rot90(base, k=k)):
                raise RuntimeError(f"saved image is not an exact pixel rotation: {paths[k]}")
    records = []
    for item in items:
        for angle in ANGLES:
            path = preprocessed_path(args.output, item, angle)
            if path.is_file():
                records.append({
                    "class": item.category,
                    "name": item.name,
                    "angle_deg": angle,
                    "source": str(item.path.resolve()),
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                })
    if records:
        manifest = args.output / "inputs_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        print(f"wrote {manifest}")


class PreparedImageProcessor:
    """Hunyuan processor for images already recentered by ``prepare``.

    The stock processor recentres every call.  That would make the documented
    "recenter, then rotate" protocol pass through a second content-dependent
    preprocessing operation.  This adapter only composites the stored alpha on
    white and converts RGB/mask arrays to the model's [-1, 1] tensors.
    """

    def __init__(self, size: int):
        self.size = size

    def __call__(self, image, **_kwargs):
        from PIL import Image
        from hy3dgen.shapegen.preprocessors import array_to_tensor

        if isinstance(image, (str, Path)):
            image = Image.open(image)
        rgba = np.asarray(image.convert("RGBA"))
        if rgba.shape[:2] != (self.size, self.size):
            raise ValueError(f"prepared image must be {self.size}x{self.size}, got {rgba.shape[:2]}")
        # ``prepare`` stored the exact RGB already produced by Hunyuan's
        # recentering function (including compositing on white).  Alpha is kept
        # only to carry the corresponding object mask; compositing again here
        # would whiten antialiased boundary pixels twice.
        rgb = rgba[..., :3]
        mask = rgba[..., 3:4]
        return {"image": array_to_tensor(rgb), "mask": array_to_tensor(mask)}


def command_generate(args: argparse.Namespace) -> None:
    add_hunyuan_source(args.hunyuan)
    import torch
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    items = read_items(args.dataset, args.classes, args.limit)
    missing_inputs = [preprocessed_path(args.output, item, angle)
                      for item in items for angle in args.angles
                      if not preprocessed_path(args.output, item, angle).is_file()]
    if missing_inputs:
        raise FileNotFoundError(f"{len(missing_inputs)} prepared inputs are missing; run the prepare stage first")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    print(f"loading {args.model} / {args.subfolder}")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.model,
        subfolder=args.subfolder,
        variant=args.variant,
        use_safetensors=not args.no_safetensors,
        device=args.device,
        dtype=dtype,
    )
    pipeline.image_processor = PreparedImageProcessor(args.image_size)
    if args.cpu_offload:
        pipeline.enable_model_cpu_offload(device=args.device)
    if args.flashvdm:
        pipeline.enable_flashvdm(topk_mode=args.flashvdm_topk)
    config = {
        "dataset": str(args.dataset.resolve()),
        "hunyuan_source": str(args.hunyuan.resolve()),
        "model": args.model,
        "subfolder": args.subfolder,
        "variant": args.variant,
        "dtype": args.dtype,
        "device": args.device,
        "base_seed": args.seed,
        "seed_rule": "base_seed + metadata.csv row index",
        "octree_resolution": args.octree_resolution,
        "num_chunks": args.num_chunks,
        "guidance_scale": args.guidance_scale,
        "flashvdm": args.flashvdm,
    }
    guard_protocol(args.output / "generation_config.json", config, args.overwrite, "generation")
    append_jsonl(args.output / "generation_requests.jsonl", {
        "requested_unix": time.time(),
        "angles": args.angles,
        "steps": args.steps,
        "classes": args.classes or ["airplane", "chair", "car"],
        "limit_per_class": args.limit,
        "overwrite": args.overwrite,
    })
    tasks = [(item, angle, steps) for item in items for steps in args.steps for angle in args.angles]
    failures = args.output / "generation_failures.jsonl"
    status_log = args.output / "generation_status.jsonl"
    for number, (item, angle, steps) in enumerate(tasks, 1):
        destination = mesh_path(args.output, item, angle, steps)
        if destination.is_file() and destination.stat().st_size > 0 and not args.overwrite:
            print(f"[{number}/{len(tasks)}] skip {destination.relative_to(args.output)}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        seed = args.seed + item.index
        print(f"[{number}/{len(tasks)}] {item.category}/{item.name} angle={angle} steps={steps} seed={seed}")
        started = time.time()
        try:
            generator = torch.Generator(device=args.device).manual_seed(seed)
            image = Image.open(preprocessed_path(args.output, item, angle)).convert("RGBA")
            result = pipeline(
                image=image,
                num_inference_steps=steps,
                octree_resolution=args.octree_resolution,
                num_chunks=args.num_chunks,
                guidance_scale=args.guidance_scale,
                generator=generator,
                output_type="trimesh",
                enable_pbar=not args.no_progress,
            )
            mesh = result[0] if result else None
            if mesh is None:
                raise RuntimeError(
                    "Hunyuan returned no mesh: the decoded field did not contain "
                    "the requested Marching-Cubes level. This can occur at very "
                    "low solver-step counts and should be recorded as a generation failure."
                )
            temporary = destination.with_suffix(".ply.tmp")
            mesh.export(temporary, file_type="ply")
            temporary.replace(destination)
            append_jsonl(status_log, {
                "time": time.time(), "elapsed_seconds": time.time() - started,
                "status": "complete", "class": item.category, "name": item.name,
                "angle_deg": angle, "steps": steps, "seed": seed,
                "mesh": str(destination.resolve()),
            })
        except Exception as exc:
            record = {
                "time": time.time(), "elapsed_seconds": time.time() - started,
                "status": "failed", "class": item.category, "name": item.name,
                "angle_deg": angle, "steps": steps, "seed": seed,
                "error": repr(exc),
            }
            append_jsonl(failures, record)
            append_jsonl(status_log, record)
            eprint(f"FAILED: {record}")
            if args.fail_fast:
                raise


def load_mesh(path: Path):
    import trimesh

    mesh = trimesh.load(path, process=False, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        geometries = tuple(mesh.geometry.values())
        if not geometries:
            raise ValueError(f"mesh scene is empty: {path}")
        mesh = trimesh.util.concatenate(geometries)
    if len(mesh.faces) == 0:
        raise ValueError(f"mesh has no faces: {path}")
    return mesh


def stable_seed(text: str, base: int = 0) -> int:
    value = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")
    return (value + base) % (2**32)


def sample_points(path: Path, count: int, seed: int, unit_sphere: bool) -> np.ndarray:
    import trimesh

    mesh = load_mesh(path)
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    points = np.asarray(points, dtype=np.float64)
    if unit_sphere:
        points -= points.mean(axis=0, keepdims=True)
        scale = np.linalg.norm(points, axis=1).max()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"cannot unit-normalise degenerate mesh: {path}")
        points /= scale
    return points


def rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(axis)


def align_points(points: np.ndarray, angle: int, axis: str, sign: int) -> np.ndarray:
    return points @ rotation_matrix(axis, sign * angle).T


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    a_to_b = cKDTree(b).query(a, workers=-1)[0]
    b_to_a = cKDTree(a).query(b, workers=-1)[0]
    return float(a_to_b.mean() + b_to_a.mean())


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def summarise_rows(rows: list[dict], value_fields: Sequence[str], group_fields: Sequence[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    output = []
    for key, members in sorted(groups.items()):
        summary = dict(zip(group_fields, key))
        summary["n"] = len(members)
        for field in value_fields:
            values = np.asarray([float(member[field]) for member in members], dtype=float)
            summary[f"{field}_mean"] = float(values.mean())
            summary[f"{field}_std"] = float(values.std(ddof=0))
            summary[f"{field}_median"] = float(np.median(values))
            summary[f"{field}_q25"] = percentile(values, 25)
            summary[f"{field}_q75"] = percentile(values, 75)
        output.append(summary)
    return output


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        raise ValueError(f"cannot infer columns for empty CSV: {path}")
    names = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def command_chamfer(args: argparse.Namespace) -> None:
    items = read_items(args.dataset, args.classes, args.limit)
    metric_dir = args.output / "metrics"
    raw_path = metric_dir / "chamfer.csv"
    protocol = {
        "points": args.points,
        "sample_seed": args.sample_seed,
        "unit_sphere": True,
        "mesh_axis": args.mesh_axis,
        "mesh_sign": args.mesh_sign,
    }
    guard_protocol(metric_dir / "chamfer_config.json", protocol, args.overwrite, "Chamfer")
    completed = set()
    if raw_path.is_file() and not args.overwrite:
        completed = {
            (row["name"], int(row["angle_deg"]), int(row["steps"]))
            for row in read_csv(raw_path)
        }
    if args.overwrite and raw_path.exists():
        raw_path.unlink()
    missing = []
    tasks = [(item, steps) for item in items for steps in args.steps]
    for number, (item, steps) in enumerate(tasks, 1):
        pending_angles = [
            angle for angle in ANGLES[1:]
            if (item.name, angle, steps) not in completed
        ]
        if not pending_angles:
            continue
        reference_path = mesh_path(args.output, item, 0, steps)
        paths = {angle: mesh_path(args.output, item, angle, steps) for angle in ANGLES}
        absent = [path for path in paths.values() if not path.is_file()]
        if absent:
            missing.extend(absent)
            continue
        print(f"[{number}/{len(tasks)}] Chamfer {item.category}/{item.name} steps={steps}")
        ref = sample_points(reference_path, args.points,
                            stable_seed(str(reference_path), args.sample_seed), True)
        for angle in pending_angles:
            current_path = paths[angle]
            current = sample_points(current_path, args.points,
                                    stable_seed(str(current_path), args.sample_seed), True)
            aligned = align_points(current, angle, args.mesh_axis, args.mesh_sign)
            direct = chamfer_distance(aligned, ref)
            minimum = min(chamfer_distance(
                aligned @ rotation_matrix(args.mesh_axis, extra).T, ref
            ) for extra in ANGLES)
            append_csv_row(raw_path, {
                "class": item.category, "name": item.name, "angle_deg": angle,
                "steps": steps, "chamfer": direct, "chamfer_c4_min": minimum,
                "points": args.points, "mesh_axis": args.mesh_axis,
                "inverse_rotation_sign": args.mesh_sign,
            })
    if missing:
        eprint(f"warning: skipped {len(missing)} missing meshes (first: {missing[0]})")
    rows = read_csv(raw_path) if raw_path.is_file() else []
    if not rows:
        raise RuntimeError("no complete C4 mesh orbits were found")
    summary = summarise_rows(
        rows, ("chamfer", "chamfer_c4_min"), ("class", "steps", "angle_deg")
    )
    summary.extend(summarise_rows(
        rows, ("chamfer", "chamfer_c4_min"), ("class", "steps")
    ))
    write_csv(metric_dir / "chamfer_summary.csv", summary)
    print(f"wrote {raw_path} and chamfer_summary.csv")


@contextlib.contextmanager
def working_directory(path: Path):
    before = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def load_ulip(ulip_root: Path, checkpoint: Path, device: str):
    """Load official ULIP PointBERT without relying on its cwd-relative wrapper."""
    if not (ulip_root / "ULIP/models/ULIP_models.py").is_file():
        raise FileNotFoundError(f"ULIP source not found under {ulip_root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"ULIP checkpoint not found: {checkpoint}\n"
            "Expected the official PointBERT zero-shot checkpoint; do not substitute "
            "a CLIP-only model because it does not encode 3D point clouds."
        )
    import torch
    import timm

    # The recovered ULIP checkout mixes package-qualified imports
    # (``ULIP.models``) with repository-relative top-level imports
    # (``models.pointbert``), so both roots must be importable.
    sys.path.insert(0, str(ulip_root / "ULIP"))
    sys.path.insert(0, str(ulip_root))
    with working_directory(ulip_root):
        from ULIP.models.ULIP_models import ULIP_PointBERT

        model = ULIP_PointBERT(args=None)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint_data.get("state_dict", checkpoint_data)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    try:
        config = timm.data.resolve_model_data_config(model.visual)
    except AttributeError:
        config = timm.data.resolve_data_config({}, model=model.visual)
    transform = timm.data.create_transform(**config, is_training=False)
    return model, transform


def ulip_image_feature(model, transform, image_path: Path, device: str):
    import torch
    from PIL import Image

    image = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        feature = model.encode_image(image.float())
        return feature / feature.norm(dim=-1, keepdim=True)


def ulip_pc_feature(model, points: np.ndarray, device: str):
    import torch

    tensor = torch.from_numpy(points.astype(np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        feature = model.encode_pc(tensor)
        return feature / feature.norm(dim=-1, keepdim=True)


def append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def bootstrap_ci(values: np.ndarray, seed: int, samples: int = 10000) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return float(lo), float(hi)


def summarise_ulip(path: Path, output_path: Path, bootstrap_seed: int) -> None:
    raw = read_csv(path)
    groups: dict[tuple, list[float]] = defaultdict(list)
    for row in raw:
        groups[(row["class"], int(row["steps"]), int(row["angle_deg"]))].append(float(row["ulip_similarity"]))
    rows = []
    for key, values_list in sorted(groups.items()):
        values = np.asarray(values_list)
        lo, hi = bootstrap_ci(values, bootstrap_seed + stable_seed(str(key)))
        rows.append({
            "class": key[0], "steps": key[1], "angle_deg": key[2], "n": len(values),
            "mean": float(values.mean()), "std": float(values.std(ddof=0)),
            "ci95_low": lo, "ci95_high": hi,
        })
    write_csv(output_path, rows)


def command_ulip(args: argparse.Namespace) -> None:
    import torch

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    metric_dir = args.output / "metrics"
    raw_path = metric_dir / "ulip.csv"
    ulip_protocol = {
        "ulip_root": str(args.ulip_root.resolve()),
        "ulip_checkpoint": str(args.ulip_checkpoint.resolve()),
        "checkpoint_size": args.ulip_checkpoint.stat().st_size if args.ulip_checkpoint.is_file() else None,
        "points": args.points,
        "sample_seed": args.sample_seed,
        "unit_sphere": args.unit_sphere,
        "mesh_axis": args.mesh_axis,
        "mesh_sign": args.mesh_sign,
        "fixed_image_angle_deg": 0,
    }
    guard_protocol(metric_dir / "ulip_config.json", ulip_protocol, args.overwrite, "ULIP")
    model, transform = load_ulip(args.ulip_root, args.ulip_checkpoint, args.device)
    items = read_items(args.dataset, args.classes, args.limit)
    completed = set()
    if raw_path.is_file() and not args.overwrite:
        completed = {(row["name"], int(row["angle_deg"]), int(row["steps"])) for row in read_csv(raw_path)}
    if args.overwrite and raw_path.exists():
        raw_path.unlink()
    tasks = [(item, angle, steps) for item in items for steps in args.steps for angle in ANGLES]
    image_features = {}
    for number, (item, angle, steps) in enumerate(tasks, 1):
        key = (item.name, angle, steps)
        if key in completed:
            continue
        path = mesh_path(args.output, item, angle, steps)
        if not path.is_file():
            eprint(f"warning: missing mesh {path}")
            continue
        if item.name not in image_features:
            image_features[item.name] = ulip_image_feature(
                model, transform, preprocessed_path(args.output, item, 0), args.device
            )
        print(f"[{number}/{len(tasks)}] ULIP {item.category}/{item.name} angle={angle} steps={steps}")
        points = sample_points(path, args.points, stable_seed(str(path), args.sample_seed), args.unit_sphere)
        points = align_points(points, angle, args.mesh_axis, args.mesh_sign)
        pc_feature = ulip_pc_feature(model, points, args.device)
        score = float((pc_feature @ image_features[item.name].T).item())
        append_csv_row(raw_path, {
            "class": item.category, "name": item.name, "angle_deg": angle,
            "steps": steps, "ulip_similarity": score, "points": args.points,
            "fixed_image_angle_deg": 0, "mesh_axis": args.mesh_axis,
            "inverse_rotation_sign": args.mesh_sign,
            "unit_sphere_normalized": int(args.unit_sphere),
        })
    summarise_ulip(raw_path, metric_dir / "ulip_summary.csv", args.bootstrap_seed)

    # Evaluator control: keep the upright mesh fixed and rotate only ULIP's image input.
    control_path = metric_dir / "ulip_image_rotation_control.csv"
    if args.overwrite and control_path.exists():
        control_path.unlink()
    done_control = set()
    if control_path.is_file():
        done_control = {(row["name"], int(row["image_angle_deg"])) for row in read_csv(control_path)}
    for item in items:
        ref_path = mesh_path(args.output, item, 0, args.control_steps)
        if not ref_path.is_file():
            continue
        points = sample_points(ref_path, args.points, stable_seed(str(ref_path), args.sample_seed), args.unit_sphere)
        pc_feature = ulip_pc_feature(model, points, args.device)
        for angle in ANGLES:
            if (item.name, angle) in done_control:
                continue
            image_feature = ulip_image_feature(
                model, transform, preprocessed_path(args.output, item, angle), args.device
            )
            append_csv_row(control_path, {
                "class": item.category, "name": item.name,
                "image_angle_deg": angle, "mesh_angle_deg": 0,
                "steps": args.control_steps,
                "ulip_similarity": float((pc_feature @ image_feature.T).item()),
            })
    print(f"wrote {raw_path}, ulip_summary.csv, and {control_path}")


def group_average(probs: np.ndarray) -> np.ndarray:
    k = np.arange(4)
    scores = np.stack([
        np.log(probs[:, k, (rotation + k) % 4] + 1e-12).mean(axis=1)
        for rotation in range(4)
    ], axis=1)
    return (scores.argmax(axis=1)[:, None] + k) % 4


def load_predictions(path: Path, expected_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray | None]:
    data = np.load(path)
    names = [str(x) for x in data["names"]]
    lookup = {name: index for index, name in enumerate(names)}
    missing = [name for name in expected_names if name not in lookup]
    if missing:
        raise ValueError(f"prediction file {path} is missing {len(missing)} names, e.g. {missing[0]}")
    order = [lookup[name] for name in expected_names]
    predictions = np.asarray(data["pred"])[order]
    probabilities = np.asarray(data["probs"])[order] if "probs" in data else None
    if predictions.shape != (len(expected_names), 4):
        raise ValueError(f"unexpected prediction shape {predictions.shape} in {path}")
    return predictions, probabilities


def orientation_metric_rows(items: Sequence[Item], predictors: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    target = np.arange(4)
    for predictor, predictions in predictors.items():
        correct = predictions == target
        offsets = (predictions - target) % 4
        consistent = (offsets == offsets[:, :1]).all(axis=1)
        for category in sorted({item.category for item in items}) + ["all"]:
            mask = np.ones(len(items), dtype=bool) if category == "all" else np.array(
                [item.category == category for item in items]
            )
            rows.append({
                "predictor": predictor, "class": category,
                "accuracy_orbit": float(correct[mask].mean()),
                "accuracy_upright": float(correct[mask, 0].mean()),
                "orbit_consistency": float(consistent[mask].mean()),
                "images": int(mask.sum()), "inputs": int(mask.sum() * 4),
            })
    return rows


def command_correctors(args: argparse.Namespace) -> None:
    items = read_items(args.dataset, args.classes, args.limit)
    names = [item.name for item in items]
    learned, probabilities = load_predictions(args.resnet_predictions, names)
    equivariant, _ = load_predictions(args.equivariant_predictions, names)
    if probabilities is None:
        raise ValueError("ResNet prediction archive has no probabilities for symmetrisation")
    predictors = {
        "learned": learned,
        "equivariant_cnn": equivariant,
        "symmetrised": group_average(probabilities),
    }
    metric_dir = args.output / "metrics"
    write_csv(metric_dir / "orientation_predictors.csv", orientation_metric_rows(items, predictors))

    ulip_lookup = {}
    ulip_path = metric_dir / "ulip.csv"
    if ulip_path.is_file():
        for row in read_csv(ulip_path):
            if int(row["steps"]) == args.steps:
                ulip_lookup[(row["name"], int(row["angle_deg"]) // 90)] = float(row["ulip_similarity"])
    chamfer_lookup = {}
    chamfer_path = metric_dir / "chamfer.csv"
    if chamfer_path.is_file():
        for row in read_csv(chamfer_path):
            if int(row["steps"]) == args.steps:
                chamfer_lookup[(row["name"], int(row["angle_deg"]) // 90)] = float(row["chamfer"])
    downstream = []
    for index, item in enumerate(items):
        for predictor, predictions in predictors.items():
            for k in range(4):
                source_k = int((k - predictions[index, k]) % 4)
                row = {
                    "class": item.category, "name": item.name, "input_angle_deg": 90 * k,
                    "input_group": "upright" if k == 0 else "rotated",
                    "predictor": predictor, "predicted_angle_deg": 90 * int(predictions[index, k]),
                    "canonical_source_angle_deg": 90 * source_k, "steps": args.steps,
                }
                if (item.name, source_k) in ulip_lookup:
                    row["ulip_similarity"] = ulip_lookup[(item.name, source_k)]
                if source_k == 0:
                    row["chamfer"] = 0.0
                elif (item.name, source_k) in chamfer_lookup:
                    row["chamfer"] = chamfer_lookup[(item.name, source_k)]
                downstream.append(row)
        # Include the uncorrected baseline in the same tidy format.
        for k in range(4):
            row = {
                "class": item.category, "name": item.name, "input_angle_deg": 90 * k,
                "input_group": "upright" if k == 0 else "rotated", "predictor": "none",
                "predicted_angle_deg": "", "canonical_source_angle_deg": 90 * k,
                "steps": args.steps,
            }
            if (item.name, k) in ulip_lookup:
                row["ulip_similarity"] = ulip_lookup[(item.name, k)]
            if k == 0:
                row["chamfer"] = 0.0
            elif (item.name, k) in chamfer_lookup:
                row["chamfer"] = chamfer_lookup[(item.name, k)]
            downstream.append(row)
    write_csv(metric_dir / "corrected_per_input.csv", downstream)
    summaries = []
    for metric in ("ulip_similarity", "chamfer"):
        available = [row for row in downstream if metric in row]
        if not available:
            continue
        grouped: dict[tuple, list[float]] = defaultdict(list)
        for row in available:
            grouped[(row["class"], row["input_group"], row["predictor"])].append(float(row[metric]))
        for key, value_list in sorted(grouped.items()):
            values = np.asarray(value_list, dtype=float)
            summaries.append({
                "metric": metric, "class": key[0], "input_group": key[1],
                "predictor": key[2], "n": len(values), "mean": float(values.mean()),
                "std": float(values.std(ddof=0)), "median": float(np.median(values)),
                "q25": percentile(values, 25), "q75": percentile(values, 75),
            })
    write_csv(metric_dir / "corrected_summary.csv", summaries)
    print(f"wrote orientation_predictors.csv, corrected_per_input.csv, and corrected_summary.csv in {metric_dir}")


def command_plot(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_dir = args.output / "metrics"
    summary_path = metric_dir / "ulip_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"run the ULIP stage first: {summary_path}")
    rows = read_csv(summary_path)
    if args.steps is not None:
        selected_steps = set(args.steps)
        rows = [row for row in rows if int(row["steps"]) in selected_steps]
    categories = [category for category in ("airplane", "chair", "car")
                  if any(row["class"] == category for row in rows)]
    colors = {0: "#1f77b4", 90: "#ff7f0e", 180: "#2ca02c", 270: "#d62728"}
    fig, axes = plt.subplots(
        1, len(categories), figsize=(6 * len(categories), 4.5), squeeze=False,
        constrained_layout=True,
    )
    for axis, category in zip(axes[0], categories):
        for angle in ANGLES:
            selected = sorted((row for row in rows if row["class"] == category and int(row["angle_deg"]) == angle),
                              key=lambda row: int(row["steps"]))
            if not selected:
                continue
            x = np.asarray([int(row["steps"]) for row in selected])
            y = np.asarray([float(row["mean"]) for row in selected])
            low = np.asarray([float(row["ci95_low"]) for row in selected])
            high = np.asarray([float(row["ci95_high"]) for row in selected])
            axis.plot(x, y, marker="o", color=colors[angle], label=f"{angle}°")
            axis.fill_between(x, low, high, color=colors[angle], alpha=0.15)
        axis.set_title(category.capitalize())
        axis.set_xlabel("ODE solver steps")
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Fixed-reference ULIP similarity")
    axes[0, -1].legend(frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(metric_dir / f"ulip_by_steps.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {metric_dir / 'ulip_by_steps.png'} and .pdf")

    chamfer_path = metric_dir / "chamfer.csv"
    if not chamfer_path.is_file():
        return
    chamfer_rows = read_csv(chamfer_path)
    if args.steps is not None:
        selected_steps = set(args.steps)
        chamfer_rows = [row for row in chamfer_rows if int(row["steps"]) in selected_steps]
    chamfer_categories = [
        category for category in ("airplane", "chair", "car")
        if any(row["class"] == category for row in chamfer_rows)
    ]
    for field, stem, ylabel in (
        ("chamfer", "chamfer_by_steps", "Aligned Chamfer distance"),
        ("chamfer_c4_min", "chamfer_c4_min_by_steps", r"$C_4$-min Chamfer distance"),
    ):
        cfig, caxes = plt.subplots(
            1, len(chamfer_categories), figsize=(6 * len(chamfer_categories), 4.5),
            squeeze=False, constrained_layout=True,
        )
        for axis, category in zip(caxes[0], chamfer_categories):
            for angle in ANGLES[1:]:
                grouped: dict[int, list[float]] = defaultdict(list)
                for row in chamfer_rows:
                    if row["class"] == category and int(row["angle_deg"]) == angle:
                        grouped[int(row["steps"])].append(float(row[field]))
                if not grouped:
                    continue
                x = np.asarray(sorted(grouped))
                values = [np.asarray(grouped[step], dtype=float) for step in x]
                y = np.asarray([value.mean() for value in values])
                intervals = [
                    bootstrap_ci(value, stable_seed(f"{field}:{category}:{angle}:{step}"))
                    for step, value in zip(x, values)
                ]
                low = np.asarray([interval[0] for interval in intervals])
                high = np.asarray([interval[1] for interval in intervals])
                axis.plot(x, y, marker="o", color=colors[angle], label=f"{angle}°")
                axis.fill_between(x, low, high, color=colors[angle], alpha=0.15)
            axis.set_title(category.capitalize())
            axis.set_xlabel("ODE solver steps")
            axis.grid(alpha=0.25)
        caxes[0, 0].set_ylabel(ylabel)
        caxes[0, -1].legend(frameon=False)
        for extension in ("png", "pdf"):
            cfig.savefig(metric_dir / f"{stem}.{extension}", dpi=200, bbox_inches="tight")
        plt.close(cfig)
        print(f"wrote {metric_dir / f'{stem}.png'} and .pdf")


def common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--hunyuan", type=Path, default=DEFAULT_HUNYUAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)


def selection_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--classes", nargs="+", choices=("airplane", "chair", "car"))
    parser.add_argument("--limit", type=int, help="limit per class (useful for smoke tests)")


def geometry_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mesh-axis", choices=("x", "y", "z"), default="z",
                        help="viewing axis in Hunyuan mesh coordinates")
    parser.add_argument("--mesh-sign", type=int, choices=(-1, 1), default=-1,
                        help="right-hand sign used to undo a positive PIL/CCW input rotation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check data, code, checkpoints, and accelerator")
    common_parser(doctor)
    doctor.add_argument("--ulip-root", type=Path, default=DEFAULT_ULIP_ROOT)
    doctor.add_argument("--ulip-checkpoint", type=Path, default=DEFAULT_ULIP_CHECKPOINT)
    doctor.add_argument("--resnet-predictions", type=Path, default=DEFAULT_RESNET_PREDICTIONS)
    doctor.add_argument("--equivariant-predictions", type=Path, default=DEFAULT_EQUIVARIANT_PREDICTIONS)
    doctor.set_defaults(function=command_doctor)

    prepare = subparsers.add_parser("prepare", help="background-remove, recenter, and make exact C4 copies")
    common_parser(prepare)
    selection_parser(prepare)
    prepare.add_argument("--image-size", type=int, default=512)
    prepare.add_argument("--border-ratio", type=float, default=0.15)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(function=command_prepare)

    generate = subparsers.add_parser("generate", help="generate all Hunyuan meshes (resumable)")
    common_parser(generate)
    selection_parser(generate)
    generate.add_argument("--model", default="tencent/Hunyuan3D-2")
    generate.add_argument("--subfolder", default="hunyuan3d-dit-v2-0-turbo")
    generate.add_argument("--variant", default="fp16")
    generate.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--steps", type=parse_int_list, default=(1, 2, 4, 5, 8, 10))
    generate.add_argument("--angles", type=parse_angles, default=ANGLES)
    generate.add_argument("--seed", type=int, default=12345)
    generate.add_argument("--image-size", type=int, default=512)
    generate.add_argument("--octree-resolution", type=int, default=384)
    generate.add_argument("--num-chunks", type=int, default=20000)
    generate.add_argument("--guidance-scale", type=float, default=5.0)
    generate.add_argument("--cpu-offload", action="store_true")
    generate.add_argument(
        "--flashvdm", action=argparse.BooleanOptionalAction, default=True,
        help="use the FlashVDM VAE decoder (--no-flashvdm disables it)",
    )
    generate.add_argument("--flashvdm-topk", default="mean")
    generate.add_argument("--no-safetensors", action="store_true")
    generate.add_argument("--no-progress", action="store_true")
    generate.add_argument("--overwrite", action="store_true")
    generate.add_argument("--fail-fast", action="store_true")
    generate.set_defaults(function=command_generate)

    chamfer = subparsers.add_parser("chamfer", help="compute resumable CD and C4-min CD sweeps")
    common_parser(chamfer)
    selection_parser(chamfer)
    geometry_parser(chamfer)
    chamfer.add_argument("--steps", type=parse_int_list, default=(10,))
    chamfer.add_argument("--points", type=int, default=30000)
    chamfer.add_argument("--sample-seed", type=int, default=0)
    chamfer.add_argument("--overwrite", action="store_true")
    chamfer.set_defaults(function=command_chamfer)

    ulip = subparsers.add_parser("ulip", help="compute fixed-reference ULIP-I and evaluator control")
    common_parser(ulip)
    selection_parser(ulip)
    geometry_parser(ulip)
    ulip.add_argument("--ulip-root", type=Path, default=DEFAULT_ULIP_ROOT,
                      help="directory containing the ULIP/ Python package")
    ulip.add_argument("--ulip-checkpoint", type=Path, default=DEFAULT_ULIP_CHECKPOINT)
    ulip.add_argument("--device", default="cuda")
    ulip.add_argument("--steps", type=parse_int_list, default=(1, 2, 4, 5, 8, 10))
    ulip.add_argument("--control-steps", type=int, default=10)
    ulip.add_argument("--points", type=int, default=8192)
    ulip.add_argument("--sample-seed", type=int, default=0)
    ulip.add_argument("--bootstrap-seed", type=int, default=0)
    ulip.add_argument("--unit-sphere", action="store_true",
                      help="normalise point clouds before ULIP (off matches the recovered evaluator)")
    ulip.add_argument("--overwrite", action="store_true")
    ulip.set_defaults(function=command_ulip)

    correctors = subparsers.add_parser("correctors", help="evaluate predictor and corrected generation results")
    common_parser(correctors)
    selection_parser(correctors)
    correctors.add_argument("--resnet-predictions", type=Path, default=DEFAULT_RESNET_PREDICTIONS)
    correctors.add_argument("--equivariant-predictions", type=Path, default=DEFAULT_EQUIVARIANT_PREDICTIONS)
    correctors.add_argument("--steps", type=int, default=10)
    correctors.set_defaults(function=command_correctors)

    plot = subparsers.add_parser("plot", help="render the ULIP solver-step figure")
    common_parser(plot)
    plot.add_argument("--steps", type=parse_int_list,
                      help="only plot these solver step counts")
    plot.set_defaults(function=command_plot)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("dataset", "hunyuan", "output", "ulip_root", "ulip_checkpoint",
                 "resnet_predictions", "equivariant_predictions"):
        if hasattr(args, name) and getattr(args, name) is not None:
            setattr(args, name, Path(getattr(args, name)).expanduser().resolve())
    args.function(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
