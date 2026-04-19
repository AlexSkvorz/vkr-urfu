#!/usr/bin/env python3
"""
Pseudo-labeling ансамблем SegFormer-B2 + UNet++ (EfficientNet-B4).

Что делает:
- загружает 2 чекпоинта из train.py;
- усредняет вероятности моделей;
- бинаризует маску;
- оставляет крупнейшую компоненту;
- сохраняет annotations_vgg.json;
- при необходимости сохраняет PNG-маски и overlay;
- при необходимости materialize'ит исходные изображения в output_dir
  (symlink / hardlink / copy), чтобы каталог был совместим с train.py.

Примеры запуска

Реальные неразмеченные:
    uv run python3 gen_synthetic/pseudo_label.py \
        --image_dir dataset/dataset_raw/all_images \
        --output_dir dataset/real_annotated \
        --weights output/segformer_nvidia_mit-b2_best.pt \
        --weights2 output/unetpp_efficientnet-b4_best.pt \
        --exclude_dir dataset/karelin-newt dataset/ribbed-newt \
        --save_overlay \
        --link_mode symlink

Синтетика:
    uv run python3 gen_synthetic/pseudo_label.py \
        --image_dir dataset/synthetic \
        --output_dir dataset/synthetic_annotated \
        --weights output/segformer_nvidia_mit-b2_best.pt \
        --weights2 output/unetpp_efficientnet-b4_best.pt \
        --save_overlay \
        --link_mode symlink
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from transformers import SegformerForSemanticSegmentation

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


# ============================================================================
# Аргументы
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pseudo-labeling ансамблем SegFormer + UNet++")

    parser.add_argument("--image_dir", type=Path, required=True, help="Папка с исходными изображениями")
    parser.add_argument("--output_dir", type=Path, required=True, help="Куда сохранить pseudo-labeling результат")
    parser.add_argument("--weights", type=Path, required=True, help="Путь к весам SegFormer")
    parser.add_argument("--weights2", type=Path, required=True, help="Путь к весам UNet++")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Порог бинаризации; если не задан, берётся из чекпоинта SegFormer",
    )
    parser.add_argument(
        "--min_area_ratio",
        type=float,
        default=0.005,
        help="Мин. доля площади маски от изображения",
    )
    parser.add_argument(
        "--exclude_dir",
        type=Path,
        nargs="*",
        default=[],
        help="Папки с уже размеченными изображениями, которые нужно исключить",
    )
    parser.add_argument(
        "--save_masks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Сохранять PNG-маски",
    )
    parser.add_argument(
        "--save_overlay",
        action="store_true",
        default=False,
        help="Сохранять overlay-предпросмотр",
    )
    parser.add_argument(
        "--link_mode",
        type=str,
        default="symlink",
        choices=["none", "symlink", "hardlink", "copy"],
        help=(
            "Как materialize'ить исходные изображения в output_dir для совместимости с train.py. "
            "none = ничего не переносить"
        ),
    )
    parser.add_argument("--device", type=str, default="cuda", help="cuda / cpu")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument(
        "--keep_largest_component",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Оставлять только крупнейшую компоненту",
    )
    parser.add_argument(
        "--polygon_epsilon_ratio",
        type=float,
        default=0.002,
        help="Коэффициент упрощения полигона для approxPolyDP",
    )

    args = parser.parse_args()

    if not args.image_dir.exists():
        raise FileNotFoundError(f"Не найдена папка с изображениями: {args.image_dir}")
    if not args.weights.exists():
        raise FileNotFoundError(f"Не найден чекпоинт SegFormer: {args.weights}")
    if not args.weights2.exists():
        raise FileNotFoundError(f"Не найден чекпоинт UNet++: {args.weights2}")
    if args.min_area_ratio < 0:
        raise ValueError("--min_area_ratio должен быть >= 0")
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("--max_images должен быть > 0")

    return args


# ============================================================================
# Утилиты
# ============================================================================


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна, переключаемся на CPU")
        return torch.device("cpu")
    return torch.device(device_arg)


def collect_image_paths(image_dir: Path, max_images: int | None) -> list[Path]:
    image_paths = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix in IMAGE_EXTENSIONS
    )

    if max_images is not None:
        image_paths = image_paths[:max_images]

    if not image_paths:
        return []

    filenames = [p.name for p in image_paths]
    if len(filenames) != len(set(filenames)):
        duplicates = sorted({name for name in filenames if filenames.count(name) > 1})
        raise RuntimeError(
            "Обнаружены дублирующиеся имена файлов. "
            "Для одного annotations_vgg.json имена файлов должны быть уникальны.\n"
            f"Примеры дублей: {duplicates[:10]}"
        )

    return image_paths


def get_exclude_sets(exclude_dirs: list[Path]) -> tuple[set[str], set[str]]:
    exclude_stems: set[str] = set()
    exclude_names: set[str] = set()

    for exc_dir in exclude_dirs:
        if not exc_dir.exists():
            continue

        for path in exc_dir.rglob("*"):
            if path.is_file() and path.suffix in IMAGE_EXTENSIONS:
                exclude_stems.add(path.stem)
                exclude_names.add(path.name)

    return exclude_stems, exclude_names


def should_exclude_image(path: Path, exclude_stems: set[str], exclude_names: set[str]) -> bool:
    return path.stem in exclude_stems or path.name in exclude_names


def materialize_image(src: Path, dst: Path, mode: str) -> None:
    if mode == "none":
        return

    if dst.exists():
        return

    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Неизвестный link_mode: {mode}")


def load_rgb_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        image = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(image)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask

    largest = max(contours, key=cv2.contourArea)
    clean_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(clean_mask, [largest], contourIdx=-1, color=1, thickness=-1)
    return clean_mask


def mask_to_vgg_region(mask: np.ndarray, epsilon_ratio: float) -> dict | None:
    contours, _ = cv2.findContours(
        (mask * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_TC89_L1,
    )
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) <= 0:
        return None

    epsilon = epsilon_ratio * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    if len(approx) < 3:
        return None

    all_points_x = [int(point[0][0]) for point in approx]
    all_points_y = [int(point[0][1]) for point in approx]

    return {
        "shape_attributes": {
            "name": "polygon",
            "all_points_x": all_points_x,
            "all_points_y": all_points_y,
        },
        "region_attributes": {},
    }


def save_mask(mask: np.ndarray, mask_path: Path) -> None:
    cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))


def save_overlay(image_np: np.ndarray, mask: np.ndarray, overlay_path: Path) -> None:
    overlay = image_np.copy()
    green = np.array([0, 255, 0], dtype=np.uint8)
    overlay[mask == 1] = (
        0.5 * overlay[mask == 1] + 0.5 * green
    ).astype(np.uint8)

    cv2.imwrite(
        str(overlay_path),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
    )


# ============================================================================
# Predictor
# ============================================================================


@dataclass
class EnsemblePredictor:
    segformer: torch.nn.Module
    unetpp: torch.nn.Module
    img_size: int
    threshold: float
    device: torch.device
    transform: transforms.Compose

    @classmethod
    def from_checkpoints(
        cls,
        segformer_ckpt_path: Path,
        unetpp_ckpt_path: Path,
        device: torch.device,
        threshold_override: float | None,
    ) -> "EnsemblePredictor":
        ckpt1 = torch.load(segformer_ckpt_path, map_location=device)
        ckpt2 = torch.load(unetpp_ckpt_path, map_location=device)

        segformer_encoder = ckpt1.get("encoder", "nvidia/mit-b2")
        img_size = int(ckpt1.get("img_size", 512))
        threshold = float(ckpt1.get("threshold", 0.5))
        if threshold_override is not None:
            threshold = float(threshold_override)

        segformer = SegformerForSemanticSegmentation.from_pretrained(
            segformer_encoder,
            num_labels=1,
            ignore_mismatched_sizes=True,
        )
        segformer.load_state_dict(ckpt1["model_state"])
        segformer.to(device).eval()

        unetpp_encoder = ckpt2.get("encoder", "efficientnet-b4")
        unetpp = smp.UnetPlusPlus(
            encoder_name=unetpp_encoder,
            encoder_weights=None,
            in_channels=3,
            classes=1,
        )
        unetpp.load_state_dict(ckpt2["model_state"])
        unetpp.to(device).eval()

        transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        print(
            f"Ансамбль загружен: SegFormer({segformer_encoder}) + "
            f"UNet++({unetpp_encoder}) | img_size={img_size}, threshold={threshold}"
        )

        return cls(
            segformer=segformer,
            unetpp=unetpp,
            img_size=img_size,
            threshold=threshold,
            device=device,
            transform=transform,
        )

    def predict_mask(self, image_np: np.ndarray, keep_only_largest: bool = True) -> np.ndarray:
        h_orig, w_orig = image_np.shape[:2]
        input_tensor = self.transform(image_np).unsqueeze(0).to(self.device)

        probs_list: list[torch.Tensor] = []

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

        with torch.no_grad(), autocast_context:
            sf_outputs = self.segformer(pixel_values=input_tensor)
            sf_logits = sf_outputs.logits
            if sf_logits.ndim == 3:
                sf_logits = sf_logits.unsqueeze(1)
            sf_logits = F.interpolate(
                sf_logits,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )
            probs_list.append(torch.sigmoid(sf_logits))

            unet_logits = self.unetpp(input_tensor)
            if unet_logits.ndim == 3:
                unet_logits = unet_logits.unsqueeze(1)
            probs_list.append(torch.sigmoid(unet_logits))

        avg_probs = torch.stack(probs_list, dim=0).mean(dim=0)
        avg_probs = F.interpolate(
            avg_probs,
            size=(h_orig, w_orig),
            mode="bilinear",
            align_corners=False,
        )

        mask = (avg_probs.squeeze().cpu().numpy() > self.threshold).astype(np.uint8)

        if keep_only_largest:
            mask = keep_largest_component(mask)

        return mask


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    masks_dir = output_dir / "masks"
    overlays_dir = output_dir / "overlays"

    if args.save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlay:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_image_paths(args.image_dir, args.max_images)

    if args.exclude_dir:
        exclude_stems, exclude_names = get_exclude_sets(args.exclude_dir)
        before = len(image_paths)
        image_paths = [
            path for path in image_paths
            if not should_exclude_image(path, exclude_stems, exclude_names)
        ]
        print(f"Исключено уже размеченных: {before - len(image_paths)}")

    print(f"Изображений для разметки: {len(image_paths)}")
    if not image_paths:
        return

    predictor = EnsemblePredictor.from_checkpoints(
        segformer_ckpt_path=args.weights,
        unetpp_ckpt_path=args.weights2,
        device=device,
        threshold_override=args.threshold,
    )

    annotations: dict[str, dict] = {}

    saved_count = 0
    skipped_small_count = 0
    skipped_polygon_count = 0
    error_count = 0

    for idx, image_path in enumerate(image_paths, start=1):
        try:
            image_np = load_rgb_image(image_path)
            mask = predictor.predict_mask(
                image_np=image_np,
                keep_only_largest=args.keep_largest_component,
            )

            area_ratio = float(mask.sum()) / float(mask.shape[0] * mask.shape[1])
            if area_ratio < args.min_area_ratio:
                skipped_small_count += 1
                if idx == 1 or idx % 100 == 0:
                    print(f"  [{idx}/{len(image_paths)}] SKIP small: {image_path.name} (area={area_ratio:.4f})")
                continue

            region = mask_to_vgg_region(
                mask=mask,
                epsilon_ratio=args.polygon_epsilon_ratio,
            )
            if region is None:
                skipped_polygon_count += 1
                if idx == 1 or idx % 100 == 0:
                    print(f"  [{idx}/{len(image_paths)}] SKIP polygon: {image_path.name}")
                continue

            # Для совместимости с train.py кладём/линкуем изображение в output_dir
            output_image_path = output_dir / image_path.name
            materialize_image(
                src=image_path,
                dst=output_image_path,
                mode=args.link_mode,
            )

            if args.save_masks:
                mask_path = masks_dir / f"{image_path.stem}_mask.png"
                save_mask(mask, mask_path)

            if args.save_overlay:
                overlay_path = overlays_dir / f"{image_path.stem}_overlay.jpg"
                save_overlay(image_np, mask, overlay_path)

            filesize = output_image_path.stat().st_size if output_image_path.exists() else image_path.stat().st_size
            key = f"{image_path.name}{filesize}"

            annotations[key] = {
                "filename": image_path.name,
                "size": filesize,
                "regions": {"0": region},
                "file_attributes": {},
            }

            saved_count += 1
            if idx == 1 or idx % 50 == 0:
                print(f"  [{idx}/{len(image_paths)}] OK: {image_path.name} (area={area_ratio:.1%})")

        except Exception as exc:
            print(f"  [{idx}/{len(image_paths)}] ERROR: {image_path.name}: {exc}")
            error_count += 1

    annotations_path = output_dir / "annotations_vgg.json"
    with annotations_path.open("w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)

    print("\nГотово!")
    print(f"  Сохранено: {saved_count}")
    print(f"  Пропущено (маленькая маска): {skipped_small_count}")
    print(f"  Пропущено (невалидный полигон): {skipped_polygon_count}")
    print(f"  Ошибок: {error_count}")
    print(f"  JSON: {annotations_path}")
    if args.save_masks:
        print(f"  Маски: {masks_dir}")
    if args.save_overlay:
        print(f"  Overlay: {overlays_dir}")


if __name__ == "__main__":
    main()
