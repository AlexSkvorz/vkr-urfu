"""
evaluate.py — финальная оценка baseline-моделей на фиксированной test-выборке.

Поддерживаемые семейства моделей:
    1) checkpoint-модели:
        - unetpp
        - deeplabv3plus
        - segformer
        - dinov3_frozen_linearhead

    2) zero-shot модели:
        - sam3 (text prompt)

Режимы (--mode):
    clean
    degradation
    tta

Примеры запуска:
    # Checkpoint-модели
    uv run python3 experiments/baseline/evaluate.py \
        --model-type checkpoint \
        --checkpoint output/baseline/unetpp_efficientnet-b4_best.pt \
        --mode clean

    uv run python3 experiments/baseline/evaluate.py \
        --model-type checkpoint \
        --checkpoint output/baseline/dinov3_frozen_linearhead_best.pt \
        --mode degradation

    uv run python3 experiments/baseline/evaluate.py \
        --model-type checkpoint \
        --checkpoint output/baseline/segformer_nvidia_mit-b2_best.pt \
        --mode tta

    # SAM 3
    uv run python3 experiments/baseline/evaluate.py \
        --model-type sam3 \
        --mode clean \
        --sam3-prompt "the belly section of a newt"
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from torch import nn
from tqdm import tqdm

from common import Sample, collect_samples, load_split_or_create, make_mask_from_polygon
from modeling import DINOv3SegModel, build_model_and_runtime

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

NORMALIZE = A.Normalize(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    max_pixel_value=255.0,
)

DEFAULT_SAM3_PROMPT = "the belly section of a newt"
DEFAULT_SAM3_CHECKPOINT = "weights/sam3_modelscope/facebook/sam3/sam3.pt"


# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------


def set_reproducibility(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Метрики и утилиты
# ---------------------------------------------------------------------------


def dice_score(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    pred_flat = pred.astype(np.float32).reshape(-1)
    gt_flat = gt.astype(np.float32).reshape(-1)
    intersection = (pred_flat * gt_flat).sum()
    return float((2 * intersection + eps) / (pred_flat.sum() + gt_flat.sum() + eps))



def iou_score(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    pred_flat = pred.astype(np.float32).reshape(-1)
    gt_flat = gt.astype(np.float32).reshape(-1)
    intersection = (pred_flat * gt_flat).sum()
    union = pred_flat.sum() + gt_flat.sum() - intersection
    return float((intersection + eps) / (union + eps))



def load_test_samples(dataset_dir: Path, split_cache: Path, seed: int) -> list[Sample]:
    all_samples = collect_samples(dataset_dir)
    _, _, test_samples = load_split_or_create(
        all_samples=all_samples,
        split_cache=split_cache,
        seed=seed,
    )
    print(f"Тестовая выборка: {len(test_samples)} изображений")
    return test_samples



def load_image_and_mask(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(sample.image_path) as pil:
        image = np.array(ImageOps.exif_transpose(pil).convert("RGB"))
    height, width = image.shape[:2]
    gt_mask = make_mask_from_polygon(sample.polygon_points, height, width).astype(np.uint8)
    return image, gt_mask



def resize_mask(mask: np.ndarray, img_size: int) -> np.ndarray:
    return cv2.resize(mask.astype(np.float32), (img_size, img_size), interpolation=cv2.INTER_NEAREST).astype(np.uint8)


# ---------------------------------------------------------------------------
# Деградации
# ---------------------------------------------------------------------------


def apply_gaussian_noise(image: np.ndarray, var: float = 0.01) -> np.ndarray:
    noise = np.random.normal(0, var**0.5, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) / 255.0 + noise
    return np.clip(noisy * 255.0, 0, 255).astype(np.uint8)



def apply_glare(image: np.ndarray, intensity: float = 0.6) -> np.ndarray:
    height, width = image.shape[:2]
    glare = np.zeros((height, width), dtype=np.float32)
    center_x = width // 2 + np.random.randint(-width // 4, width // 4 + 1)
    center_y = height // 2 + np.random.randint(-height // 4, height // 4 + 1)
    radius = min(height, width) // 4
    cv2.circle(glare, (center_x, center_y), radius, intensity, -1)
    glare = cv2.GaussianBlur(glare, (0, 0), max(1, radius // 2))
    result = image.astype(np.float32) / 255.0 + glare[:, :, np.newaxis]
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)



def apply_blur(image: np.ndarray, ksize: int = 9) -> np.ndarray:
    return cv2.GaussianBlur(image, (ksize, ksize), 0)



def apply_low_contrast(image: np.ndarray, factor: float = 0.4) -> np.ndarray:
    mean = image.mean()
    result = (image.astype(np.float32) - mean) * factor + mean
    return np.clip(result, 0, 255).astype(np.uint8)



def apply_color_shift(image: np.ndarray, shift: int = 40) -> np.ndarray:
    delta = np.array(
        [
            np.random.randint(-shift, shift + 1),
            np.random.randint(-shift, shift + 1),
            np.random.randint(-shift, shift + 1),
        ],
        dtype=np.int16,
    )
    result = image.astype(np.int16) + delta[np.newaxis, np.newaxis, :]
    return np.clip(result, 0, 255).astype(np.uint8)


DEGRADATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "gaussian_noise": apply_gaussian_noise,
    "glare": apply_glare,
    "blur": apply_blur,
    "low_contrast": apply_low_contrast,
    "color_shift": apply_color_shift,
}


# ---------------------------------------------------------------------------
# TTA
# ---------------------------------------------------------------------------


def flip_h(arr: np.ndarray) -> np.ndarray:
    return np.fliplr(arr).copy()



def flip_v(arr: np.ndarray) -> np.ndarray:
    return np.flipud(arr).copy()



def rot90(arr: np.ndarray) -> np.ndarray:
    return np.rot90(arr, k=1).copy()



def rot180(arr: np.ndarray) -> np.ndarray:
    return np.rot90(arr, k=2).copy()



def inv_flip_h(arr: np.ndarray) -> np.ndarray:
    return np.fliplr(arr).copy()



def inv_flip_v(arr: np.ndarray) -> np.ndarray:
    return np.flipud(arr).copy()



def inv_rot90(arr: np.ndarray) -> np.ndarray:
    return np.rot90(arr, k=-1).copy()



def inv_rot180(arr: np.ndarray) -> np.ndarray:
    return np.rot90(arr, k=-2).copy()


TTA_TRANSFORMS = [
    lambda x: x,
    flip_h,
    flip_v,
    rot90,
    rot180,
]

TTA_INVERSES = [
    lambda x: x,
    inv_flip_h,
    inv_flip_v,
    inv_rot90,
    inv_rot180,
]


# ---------------------------------------------------------------------------
# Checkpoint-модели
# ---------------------------------------------------------------------------


def is_dinov3_checkpoint(model_name: str) -> bool:
    return model_name == "dinov3_frozen_linearhead"



def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, str, int, float]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]
    img_size = int(checkpoint["img_size"])
    threshold = float(checkpoint.get("threshold", 0.5))

    if is_dinov3_checkpoint(model_name):
        backbone_path = checkpoint.get("backbone_path") or checkpoint["encoder"]
        model = DINOv3SegModel(backbone_path).to(device)
    else:
        encoder = checkpoint["encoder"]
        model, _, _, _ = build_model_and_runtime(
            model_name=model_name,
            encoder=encoder,
            encoder_weights="none",
            device=device,
            img_size=img_size,
        )

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(
        f"Загружена модель: {model_name} | img_size={img_size} | "
        f"epoch={checkpoint.get('epoch', '?')}"
    )
    return model, model_name, img_size, threshold



def predict_checkpoint_prob_map(
    model: nn.Module,
    model_name: str,
    image: np.ndarray,
    img_size: int,
    device: torch.device,
) -> np.ndarray:
    if is_dinov3_checkpoint(model_name):
        if not isinstance(model, DINOv3SegModel):
            raise TypeError("Для DINOv3 ожидалась модель DINOv3SegModel")

        encoded = model.processor(images=[image], return_tensors="pt")
        pixel_values = encoded["pixel_values"].to(device)

        with torch.no_grad():
            logits = model(pixel_values, out_size=img_size)
            probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

        return probs.astype(np.float32)

    transform = A.Compose([A.Resize(img_size, img_size), NORMALIZE, ToTensorV2()])
    aug = transform(image=image)
    image_t = aug["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        if model_name == "segformer":
            outputs = model(pixel_values=image_t)
            logits = outputs.logits
            if logits.ndim == 3:
                logits = logits.unsqueeze(1)
            logits = F.interpolate(logits, size=(img_size, img_size), mode="bilinear", align_corners=False)
        else:
            logits = model(image_t)
            if logits.ndim == 3:
                logits = logits.unsqueeze(1)

        probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

    return probs.astype(np.float32)


# ---------------------------------------------------------------------------
# SAM3
# ---------------------------------------------------------------------------


def load_sam3(device: torch.device, checkpoint_path: str):
    sys.path.insert(0, str(Path("external/sam3").resolve()))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=checkpoint_path,
        load_from_HF=False,
    )
    return Sam3Processor(model, device=str(device))



def predict_sam3_prob_map(
    processor,
    image: np.ndarray,
    img_size: int,
    prompt: str,
    device: torch.device,
) -> np.ndarray:
    pil_img = Image.fromarray(image)
    state = {}

    autocast_context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode(), autocast_context:
        state = processor.set_image(pil_img, state=state)
        state = processor.set_text_prompt(prompt=prompt, state=state)

    scores = state["scores"]
    if len(scores) == 0:
        return np.zeros((img_size, img_size), dtype=np.float32)

    best_idx = scores.argmax().item()
    mask_logits = state["masks_logits"][best_idx, 0].detach().cpu().numpy().astype(np.float32)
    return cv2.resize(mask_logits, (img_size, img_size), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Универсальный предикт
# ---------------------------------------------------------------------------


def predict_prob_map(
    model_type: str,
    predictor,
    image: np.ndarray,
    img_size: int,
    device: torch.device,
    model_name: str | None = None,
    sam3_prompt: str | None = None,
) -> np.ndarray:
    if model_type == "checkpoint":
        if model_name is None:
            raise ValueError("Для checkpoint-оценки требуется model_name")
        return predict_checkpoint_prob_map(predictor, model_name, image, img_size, device)

    if model_type == "sam3":
        if sam3_prompt is None:
            raise ValueError("Для SAM3 требуется текстовый prompt")
        return predict_sam3_prob_map(predictor, image, img_size, sam3_prompt, device)

    raise ValueError(f"Неизвестный model_type: {model_type}")


# ---------------------------------------------------------------------------
# Оценка
# ---------------------------------------------------------------------------


def evaluate_clean(
    model_type: str,
    predictor,
    samples: list[Sample],
    img_size: int,
    threshold: float,
    device: torch.device,
    model_name: str | None = None,
    sam3_prompt: str | None = None,
) -> dict[str, float]:
    dice_vals: list[float] = []
    iou_vals: list[float] = []

    for sample in tqdm(samples, desc="  clean"):
        image, gt_mask = load_image_and_mask(sample)
        gt_resized = resize_mask(gt_mask, img_size)
        probs = predict_prob_map(
            model_type=model_type,
            predictor=predictor,
            image=image,
            img_size=img_size,
            device=device,
            model_name=model_name,
            sam3_prompt=sam3_prompt,
        )
        preds = (probs > threshold).astype(np.uint8)
        dice_vals.append(dice_score(preds, gt_resized))
        iou_vals.append(iou_score(preds, gt_resized))

    return {
        "dice": float(np.mean(dice_vals)),
        "iou": float(np.mean(iou_vals)),
    }



def evaluate_degradation(
    model_type: str,
    predictor,
    samples: list[Sample],
    img_size: int,
    threshold: float,
    clean_iou: float,
    device: torch.device,
    model_name: str | None = None,
    sam3_prompt: str | None = None,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}

    for degradation_name, degradation_fn in DEGRADATIONS.items():
        dice_vals: list[float] = []
        iou_vals: list[float] = []

        for sample in tqdm(samples, desc=f"  {degradation_name}"):
            image, gt_mask = load_image_and_mask(sample)
            gt_resized = resize_mask(gt_mask, img_size)
            image_degraded = degradation_fn(image)

            probs = predict_prob_map(
                model_type=model_type,
                predictor=predictor,
                image=image_degraded,
                img_size=img_size,
                device=device,
                model_name=model_name,
                sam3_prompt=sam3_prompt,
            )
            preds = (probs > threshold).astype(np.uint8)
            dice_vals.append(dice_score(preds, gt_resized))
            iou_vals.append(iou_score(preds, gt_resized))

        mean_iou = float(np.mean(iou_vals))
        delta_iou = clean_iou - mean_iou
        results[degradation_name] = {
            "dice": float(np.mean(dice_vals)),
            "iou": mean_iou,
            "delta_iou": delta_iou,
        }
        print(f"  {degradation_name}: IoU={mean_iou:.4f} | ΔIoU={delta_iou:.4f}")

    return results



def evaluate_tta(
    model_type: str,
    predictor,
    samples: list[Sample],
    img_size: int,
    threshold: float,
    device: torch.device,
    model_name: str | None = None,
    sam3_prompt: str | None = None,
) -> dict[str, float]:
    dice_vals: list[float] = []
    iou_vals: list[float] = []

    for sample in tqdm(samples, desc="  tta"):
        image, gt_mask = load_image_and_mask(sample)
        gt_resized = resize_mask(gt_mask, img_size)

        prob_sum = np.zeros((img_size, img_size), dtype=np.float32)

        for transform_fn, inverse_fn in zip(TTA_TRANSFORMS, TTA_INVERSES):
            aug_image = transform_fn(image)
            aug_prob = predict_prob_map(
                model_type=model_type,
                predictor=predictor,
                image=aug_image,
                img_size=img_size,
                device=device,
                model_name=model_name,
                sam3_prompt=sam3_prompt,
            )
            prob_sum += inverse_fn(aug_prob)

        probs_tta = prob_sum / len(TTA_TRANSFORMS)
        preds = (probs_tta > threshold).astype(np.uint8)
        dice_vals.append(dice_score(preds, gt_resized))
        iou_vals.append(iou_score(preds, gt_resized))

    return {
        "dice": float(np.mean(dice_vals)),
        "iou": float(np.mean(iou_vals)),
    }


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def save_results_csv(results: dict, path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if mode in ("clean", "tta"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "mode", "dice", "iou"])
            writer.writerow(
                [
                    results["model"],
                    mode,
                    f"{results['dice']:.4f}",
                    f"{results['iou']:.4f}",
                ]
            )

    elif mode == "degradation":
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "degradation", "dice", "iou", "delta_iou"])
            for degradation_name, metrics in results["degradations"].items():
                writer.writerow(
                    [
                        results["model"],
                        degradation_name,
                        f"{metrics['dice']:.4f}",
                        f"{metrics['iou']:.4f}",
                        f"{metrics['delta_iou']:.4f}",
                    ]
                )

    else:
        raise ValueError(f"Неизвестный mode: {mode}")

    print(f"Результаты сохранены: {path}")


# ---------------------------------------------------------------------------
# Аргументы
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка baseline-моделей сегментации тритонов")
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["checkpoint", "sam3"],
        required=True,
        help="Тип модели для оценки",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Чекпоинт для checkpoint-модели")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--split-cache", type=Path, default=Path("output/baseline/split.json"))
    parser.add_argument("--mode", type=str, choices=["clean", "degradation", "tta"], default="clean")
    parser.add_argument("--img-size", type=int, default=None, help="Если не указан, для checkpoint берётся из ckpt")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Порог бинаризации. Для checkpoint-моделей по умолчанию берётся из ckpt, для SAM3 — из аргумента.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/baseline/results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sam3-checkpoint", type=str, default=DEFAULT_SAM3_CHECKPOINT)
    parser.add_argument("--sam3-prompt", type=str, default=DEFAULT_SAM3_PROMPT)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Главная функция
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device} | model_type={args.model_type} | mode={args.mode}")

    test_samples = load_test_samples(
        dataset_dir=args.dataset_dir,
        split_cache=args.split_cache,
        seed=args.seed,
    )

    predictor = None
    model_name: str | None = None
    run_name: str | None = None

    if args.model_type == "checkpoint":
        if args.checkpoint is None:
            raise ValueError("--checkpoint обязателен для model-type=checkpoint")

        predictor, model_name, checkpoint_img_size, checkpoint_threshold = load_checkpoint_model(args.checkpoint, device)
        img_size = args.img_size or checkpoint_img_size
        threshold = checkpoint_threshold
        run_name = args.checkpoint.stem

    elif args.model_type == "sam3":
        predictor = load_sam3(device, args.sam3_checkpoint)
        model_name = "sam3_text"
        img_size = args.img_size or 512
        threshold = args.threshold
        run_name = "sam3_text"

    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    if args.mode == "clean":
        metrics = evaluate_clean(
            model_type=args.model_type,
            predictor=predictor,
            samples=test_samples,
            img_size=img_size,
            threshold=threshold,
            device=device,
            model_name=model_name,
            sam3_prompt=args.sam3_prompt,
        )
        results = {"model": run_name, **metrics}
        print(f"\n{run_name} | Dice={metrics['dice']:.4f} | IoU={metrics['iou']:.4f}")
        save_results_csv(results, args.output_dir / f"{run_name}_clean.csv", "clean")
        return

    if args.mode == "degradation":
        clean_metrics = evaluate_clean(
            model_type=args.model_type,
            predictor=predictor,
            samples=test_samples,
            img_size=img_size,
            threshold=threshold,
            device=device,
            model_name=model_name,
            sam3_prompt=args.sam3_prompt,
        )
        print(f"\nClean IoU={clean_metrics['iou']:.4f}\n")

        degradation_results = evaluate_degradation(
            model_type=args.model_type,
            predictor=predictor,
            samples=test_samples,
            img_size=img_size,
            threshold=threshold,
            clean_iou=clean_metrics["iou"],
            device=device,
            model_name=model_name,
            sam3_prompt=args.sam3_prompt,
        )
        results = {
            "model": run_name,
            "clean_iou": clean_metrics["iou"],
            "degradations": degradation_results,
        }
        save_results_csv(results, args.output_dir / f"{run_name}_degradation.csv", "degradation")
        return

    if args.mode == "tta":
        metrics = evaluate_tta(
            model_type=args.model_type,
            predictor=predictor,
            samples=test_samples,
            img_size=img_size,
            threshold=threshold,
            device=device,
            model_name=model_name,
            sam3_prompt=args.sam3_prompt,
        )
        results = {"model": run_name, **metrics}
        print(f"\n{run_name} TTA | Dice={metrics['dice']:.4f} | IoU={metrics['iou']:.4f}")
        save_results_csv(results, args.output_dir / f"{run_name}_tta.csv", "tta")
        return

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
