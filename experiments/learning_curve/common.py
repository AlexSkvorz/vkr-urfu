from __future__ import annotations

import csv
import json
import random
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".JPG",
    ".JPEG",
    ".PNG",
    ".BMP",
    ".TIF",
    ".TIFF",
}

DATASET_ROOT_MARKERS = ("karelin-newt", "ribbed-newt")


@dataclass(frozen=True)
class TrainSample:
    image_path: Path
    species: str
    source: Literal["manual", "synthetic", "pseudo_real"]
    polygon_points: list[tuple[int, int]] | None = None
    mask_path: Path | None = None


class RawSegDataset(Dataset):
    def __init__(self, samples: list[TrainSample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        sample = self.samples[idx]

        with Image.open(sample.image_path) as pil_img:
            image = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))

        height, width = image.shape[:2]

        if sample.mask_path is not None:
            mask_img = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                raise RuntimeError(f"Не удалось прочитать маску: {sample.mask_path}")
            mask = cv2.resize(mask_img, (width, height), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)
        elif sample.polygon_points is not None:
            mask = make_mask_from_polygon(sample.polygon_points, height, width).astype(np.float32)
        else:
            raise RuntimeError(f"У sample нет ни polygon_points, ни mask_path: {sample.image_path}")

        return image, mask


def parse_vgg_json(json_path: Path) -> dict[str, list[tuple[int, int]]]:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    result: dict[str, list[tuple[int, int]]] = {}
    for entry in data.values():
        filename = entry.get("filename", "")
        regions = entry.get("regions", {})
        regions_iter = regions.values() if isinstance(regions, dict) else regions

        for region in regions_iter:
            shape = region.get("shape_attributes", {})
            if shape.get("name") != "polygon":
                continue

            xs = shape.get("all_points_x", [])
            ys = shape.get("all_points_y", [])
            if len(xs) < 3:
                continue

            result[filename] = [(int(round(x)), int(round(y))) for x, y in zip(xs, ys)]
            break

    return result


def make_mask_from_polygon(points: list[tuple[int, int]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _find_image_path(folder: Path, filename: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = folder / Path(filename).with_suffix(ext).name
        if candidate.exists():
            return candidate.resolve()

    candidate = folder / filename
    if candidate.exists():
        return candidate.resolve()

    return None


def collect_manual_samples(dataset_dir: Path) -> list[TrainSample]:
    dataset_dir = dataset_dir.resolve()
    samples: list[TrainSample] = []

    for json_path in sorted(dataset_dir.rglob("annotations_vgg.json")):
        folder = json_path.parent
        rel_parts = folder.relative_to(dataset_dir).parts
        species = "karelin" if rel_parts and "karelin" in rel_parts[0].lower() else "ribbed"

        annotations = parse_vgg_json(json_path)
        if not annotations:
            continue

        for filename, points in annotations.items():
            image_path = _find_image_path(folder, filename)
            if image_path is None:
                continue

            samples.append(
                TrainSample(
                    image_path=image_path,
                    species=species,
                    source="manual",
                    polygon_points=points,
                )
            )

    if not samples:
        raise RuntimeError(
            f"Не найдено ни одного manual sample в {dataset_dir}. Проверьте annotations_vgg.json и структуру папок."
        )

    return samples


def infer_species_from_path(path: Path) -> str:
    path_str = path.as_posix().lower()
    if "karelin" in path_str:
        return "karelin"
    if "ribbed" in path_str:
        return "ribbed"
    return "unknown"


def load_synthetic_samples(
    synth_dir: Path = Path("dataset/synthetic"),
    annot_dir: Path = Path("dataset/synthetic_annotated"),
) -> list[TrainSample]:
    synth_dir = synth_dir.resolve()
    annot_dir = annot_dir.resolve()
    masks_dir = annot_dir / "masks"

    if not masks_dir.exists():
        print(f"Синтетические маски не найдены: {masks_dir}")
        return []

    samples: list[TrainSample] = []
    for mask_path in sorted(masks_dir.glob("*_mask.png")):
        stem = mask_path.stem.replace("_mask", "")
        image_path = synth_dir / f"{stem}.png"
        if not image_path.exists():
            continue

        samples.append(
            TrainSample(
                image_path=image_path.resolve(),
                mask_path=mask_path.resolve(),
                species=infer_species_from_path(image_path),
                source="synthetic",
            )
        )

    return samples


def _build_path_keys(path_like: str | Path) -> list[str]:
    path = Path(path_like)
    keys: list[str] = []

    for candidate in (str(path), path.as_posix()):
        if candidate and candidate not in keys:
            keys.append(candidate)

    with suppress(Exception):
        resolved = str(path.resolve())
        if resolved not in keys:
            keys.append(resolved)

    parts = list(path.parts)
    parts_lower = [part.lower() for part in parts]
    for marker in DATASET_ROOT_MARKERS:
        if marker in parts_lower:
            idx = parts_lower.index(marker)
            rel_key = Path(*parts[idx:]).as_posix()
            if rel_key not in keys:
                keys.append(rel_key)
            break

    return keys


def _match_manual_sample(path_str: str, sample_index: dict[str, TrainSample]) -> TrainSample | None:
    for key in _build_path_keys(path_str):
        if key in sample_index:
            return sample_index[key]
    return None


def load_learning_curve_split(
    split_cache: Path,
    all_manual_samples: list[TrainSample],
) -> tuple[list[TrainSample], list[str], list[TrainSample], list[TrainSample]]:
    if not split_cache.exists():
        raise FileNotFoundError(f"Не найден learning curve split: {split_cache}")

    with open(split_cache, encoding="utf-8") as f:
        split = json.load(f)

    sample_index: dict[str, TrainSample] = {}
    for sample in all_manual_samples:
        for key in _build_path_keys(sample.image_path):
            sample_index[key] = sample

    def fetch_manual(paths: list[str]) -> list[TrainSample]:
        result: list[TrainSample] = []
        missing: list[str] = []

        for path_str in paths:
            sample = _match_manual_sample(path_str, sample_index)
            if sample is None:
                missing.append(path_str)
            else:
                result.append(sample)

        if missing:
            print(f"Предупреждение: не нашли {len(missing)} manual paths из split файла")

        return result

    manual_train_pool = fetch_manual(split.get("manual_train_pool", []))
    val_samples = fetch_manual(split.get("val", []))
    test_samples = fetch_manual(split.get("test", []))
    pseudo_real_paths = split.get("pseudo_real_train_pool", [])

    if not manual_train_pool or not val_samples or not test_samples:
        raise RuntimeError(
            "learning_curve_split.json не удалось корректно сопоставить с ручной разметкой. "
            "Проверь пути в split и dataset-dir."
        )

    return manual_train_pool, pseudo_real_paths, val_samples, test_samples


def load_pseudo_real_samples_from_paths(
    image_paths: list[str],
    annot_dir: Path = Path("dataset/real_annotated"),
) -> list[TrainSample]:
    annot_dir = annot_dir.resolve()
    masks_dir = annot_dir / "masks"

    if not masks_dir.exists():
        print(f"Pseudo-real masks не найдены: {masks_dir}")
        return []

    samples: list[TrainSample] = []
    missing_masks: list[tuple[str, str]] = []

    for image_path_str in image_paths:
        image_path = Path(image_path_str).resolve()
        stem = image_path.stem
        mask_path = (masks_dir / f"{stem}_mask.png").resolve()

        if image_path.exists() and mask_path.exists():
            samples.append(
                TrainSample(
                    image_path=image_path,
                    mask_path=mask_path,
                    species=infer_species_from_path(image_path),
                    source="pseudo_real",
                )
            )
        else:
            missing_masks.append((str(image_path), str(mask_path)))

    if missing_masks:
        print(f"Предупреждение: для {len(missing_masks)} pseudo-real изображений маска не найдена")

    return samples


def stratified_subset(samples: list[TrainSample], fraction: float, seed: int) -> list[TrainSample]:
    if fraction >= 1.0:
        return samples.copy()
    if fraction <= 0.0:
        return []

    rng = random.Random(seed)
    by_species: dict[str, list[TrainSample]] = {}
    for sample in samples:
        by_species.setdefault(sample.species, []).append(sample)

    selected: list[TrainSample] = []
    for items in by_species.values():
        current = items.copy()
        rng.shuffle(current)
        k = max(1, int(round(len(current) * fraction)))
        k = min(k, len(current))
        selected.extend(current[:k])

    rng.shuffle(selected)
    return selected


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def append_or_replace_results(csv_path: Path, new_row: dict[str, str | int | float]) -> None:
    rows: list[dict[str, str]] = []

    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

    filtered: list[dict[str, str]] = []
    for row in rows:
        same_key = (
            row["model_name"] == str(new_row["model_name"])
            and row["stage"] == str(new_row["stage"])
            and float(row["manual_fraction"]) == float(new_row["manual_fraction"])
        )
        if not same_key:
            filtered.append(row)

    filtered.append({k: str(v) for k, v in new_row.items()})

    fieldnames = [
        "model_name",
        "stage",
        "manual_fraction",
        "manual_count",
        "base_weak_count",
        "train_total",
        "val_count",
        "test_count",
        "best_val_dice",
        "test_dice_mean",
        "test_iou_mean",
        "checkpoint_path",
    ]

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered)
