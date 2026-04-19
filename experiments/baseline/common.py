from __future__ import annotations

import csv
import json
import random
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".bmp",
    ".JPG",
    ".JPEG",
    ".PNG",
    ".TIF",
    ".TIFF",
    ".BMP",
}

DATASET_ROOT_MARKERS = ("karelin-newt", "ribbed-newt")


@dataclass(frozen=True)
class Sample:
    image_path: Path
    polygon_points: list[tuple[int, int]]
    species: str


class CSVLogger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou"])

    def log(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_dice: float,
        val_iou: float,
    ) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_dice:.6f}",
                    f"{val_iou:.6f}",
                ]
            )


class RawNewtDataset(Dataset):
    def __init__(self, samples: list[Sample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        sample = self.samples[idx]
        with Image.open(sample.image_path) as pil_img:
            image = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))

        height, width = image.shape[:2]
        mask = make_mask_from_polygon(sample.polygon_points, height, width).astype(np.float32)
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


def collect_samples(dataset_dir: Path) -> list[Sample]:
    dataset_dir = dataset_dir.resolve()
    samples: list[Sample] = []

    for json_path in sorted(dataset_dir.rglob("annotations_vgg.json")):
        folder = json_path.parent
        rel_parts = folder.relative_to(dataset_dir).parts
        species = "karelin" if rel_parts and "karelin" in rel_parts[0].lower() else "ribbed"

        annotations = parse_vgg_json(json_path)
        if not annotations:
            continue

        for filename, points in annotations.items():
            image_path: Path | None = None

            for ext in IMAGE_EXTENSIONS:
                candidate = folder / Path(filename).with_suffix(ext).name
                if candidate.exists():
                    image_path = candidate
                    break

            if image_path is None:
                candidate = folder / filename
                if candidate.exists():
                    image_path = candidate

            if image_path is None:
                continue

            samples.append(
                Sample(
                    image_path=image_path.resolve(),
                    polygon_points=points,
                    species=species,
                )
            )

    if not samples:
        raise RuntimeError(
            f"Не найдено ни одного образца в {dataset_dir}. Проверьте структуру папок и наличие annotations_vgg.json."
        )

    return samples


def make_mask_from_polygon(points: list[tuple[int, int]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def stratified_split(
    samples: list[Sample],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 17,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    rng = random.Random(seed)

    by_species: dict[str, list[Sample]] = {}
    for sample in samples:
        by_species.setdefault(sample.species, []).append(sample)

    train_all: list[Sample] = []
    val_all: list[Sample] = []
    test_all: list[Sample] = []

    for species_samples in by_species.values():
        current = list(species_samples)
        rng.shuffle(current)

        n = len(current)
        n_test = max(1, int(n * test_frac))
        n_val = max(1, int(n * val_frac))

        test_all.extend(current[:n_test])
        val_all.extend(current[n_test : n_test + n_val])
        train_all.extend(current[n_test + n_val :])

    return train_all, val_all, test_all


def save_split(train: list[Sample], val: list[Sample], test: list[Sample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "train": [str(sample.image_path) for sample in train],
        "val": [str(sample.image_path) for sample in val],
        "test": [str(sample.image_path) for sample in test],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Разбиение сохранено: {path}")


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


def _match_sample(path_str: str, sample_index: dict[str, Sample]) -> Sample | None:
    for key in _build_path_keys(path_str):
        if key in sample_index:
            return sample_index[key]
    return None


def load_split_or_create(
    all_samples: list[Sample],
    split_cache: Path,
    seed: int,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    sample_index: dict[str, Sample] = {}
    for sample in all_samples:
        for key in _build_path_keys(sample.image_path):
            sample_index[key] = sample

    if split_cache.exists():
        print(f"Загружаем разбиение из кэша: {split_cache}")
        with open(split_cache, encoding="utf-8") as f:
            data = json.load(f)

        train = [sample for p in data.get("train", []) if (sample := _match_sample(p, sample_index)) is not None]
        val = [sample for p in data.get("val", []) if (sample := _match_sample(p, sample_index)) is not None]
        test = [sample for p in data.get("test", []) if (sample := _match_sample(p, sample_index)) is not None]

        if len(train) == 0 or len(val) == 0 or len(test) == 0:
            print("Кэш разбиения устарел или не соответствует текущему датасету. Создаём новый split.")
            train, val, test = stratified_split(all_samples, seed=seed)
            save_split(train, val, test, split_cache)
    else:
        train, val, test = stratified_split(all_samples, seed=seed)
        save_split(train, val, test, split_cache)

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise RuntimeError(
            "После загрузки split одна из выборок пустая. "
            "Проверьте split cache и структуру датасета."
        )

    return train, val, test


def dice_score(preds_binary: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> float:
    preds_flat = preds_binary.reshape(preds_binary.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)
    intersection = (preds_flat * targets_flat).sum(dim=1)
    return float(
        ((2 * intersection + eps) / (preds_flat.sum(dim=1) + targets_flat.sum(dim=1) + eps)).mean()
    )


def iou_score(preds_binary: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> float:
    preds_flat = preds_binary.reshape(preds_binary.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)
    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection
    return float(((intersection + eps) / (union + eps)).mean())
