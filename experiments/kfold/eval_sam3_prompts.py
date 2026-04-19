"""
eval_sam3_text_zeroshot.py — оценка SAM 3 в text zero-shot режиме.

Режимы:
- single split: output/baseline/split.json
- k-fold: output/kfold/kfold_splits.json

Что делает:
- для каждого prompt прогоняет SAM 3 на тестовых изображениях
- считает Dice / IoU
- печатает сводку по всем prompt
- сохраняет CSV

Запуск:
    uv run python3 experiments/kfold/eval_sam3_prompts.py --split output/baseline/split.json
    uv run python3 experiments/kfold/eval_sam3_prompts.py --split output/kfold/kfold_splits.json --kfold
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path("external/sam3").resolve()))
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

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
}

DEFAULT_PROMPTS = [
    "the belly section of a newt",  # Dice=0.9247±0.0357 IoU=0.8619±0.0599
    # "the belly area of a newt", # Dice=0.9183±0.0419 IoU=0.8516±0.0693
    # "the belly of a newt", # Dice=0.9136±0.0470 IoU=0.8442±0.0763
]


def parse_vgg_json(json_path: Path) -> dict[str, list[tuple[int, int]]]:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    result = {}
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


def normalize_key(path_str: str) -> str:
    for marker in ("karelin-newt", "ribbed-newt"):
        if marker in path_str:
            return path_str[path_str.index(marker) :]
    return path_str


def make_mask_from_polygon(points, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def collect_all_manual(dataset_dir: Path) -> dict[str, tuple[Path, list]]:
    samples = {}

    for json_path in sorted(dataset_dir.rglob("annotations_vgg.json")):
        folder = json_path.parent
        annotations = parse_vgg_json(json_path)

        for filename, points in annotations.items():
            image_path = None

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

            nk = normalize_key(str(image_path))
            samples[nk] = (image_path, points)

    return samples


def collect_all_manual_list(dataset_dir: Path) -> list[tuple[Path, list, str]]:
    samples = []

    for json_path in sorted(dataset_dir.rglob("annotations_vgg.json")):
        folder = json_path.parent
        rel_parts = folder.relative_to(dataset_dir).parts
        species = "karelin" if rel_parts and "karelin" in rel_parts[0].lower() else "ribbed"

        annotations = parse_vgg_json(json_path)
        for filename, points in annotations.items():
            image_path = None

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

            samples.append((image_path, points, species))

    return samples


def dice_score(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    p = pred.astype(np.float32).ravel()
    t = gt.astype(np.float32).ravel()
    inter = (p * t).sum()
    return float((2 * inter + eps) / (p.sum() + t.sum() + eps))


def iou_score(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    p = pred.astype(np.float32).ravel()
    t = gt.astype(np.float32).ravel()
    inter = (p * t).sum()
    union = p.sum() + t.sum() - inter
    return float((inter + eps) / (union + eps))


def evaluate_sam3_on_samples(
    processor: Sam3Processor,
    samples: list[tuple[Path, list]],
    prompt: str,
) -> list[tuple[float, float]]:
    results = []

    for i, (image_path, points) in enumerate(samples):
        with Image.open(image_path) as pil:
            img = ImageOps.exif_transpose(pil).convert("RGB")
            img_np = np.array(img)

        h, w = img_np.shape[:2]
        gt_mask = make_mask_from_polygon(points, h, w)

        state = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(img, state=state)
            state = processor.set_text_prompt(prompt=prompt, state=state)

        masks = state["masks"]
        scores = state["scores"]

        if len(scores) == 0:
            results.append((0.0, 0.0))
            print(f"  [{i + 1}/{len(samples)}] {image_path.name}: NO DETECTIONS")
            continue

        best_idx = scores.argmax().item()
        pred_mask = masks[best_idx, 0].detach().cpu().numpy().astype(np.uint8)

        if pred_mask.shape != gt_mask.shape:
            pred_mask = cv2.resize(
                pred_mask,
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )

        d = dice_score(pred_mask, gt_mask)
        io = iou_score(pred_mask, gt_mask)
        results.append((d, io))

        print(
            f"  [{i + 1}/{len(samples)}] {image_path.name}: "
            f"Dice={d:.4f} IoU={io:.4f} score={scores[best_idx].item():.3f}"
        )

    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=Path("output/baseline/split.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="weights/sam3_modelscope/facebook/sam3/sam3.pt",
    )
    parser.add_argument("--kfold", action="store_true")
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="*",
        default=DEFAULT_PROMPTS,
        help="Список prompt-ов. Если не указан, берутся DEFAULT_PROMPTS.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Загрузка SAM 3...")
    model = build_sam3_image_model(
        checkpoint_path=args.checkpoint,
        load_from_HF=False,
    )
    processor = Sam3Processor(model)
    print("SAM 3 загружен\n")

    all_manual = collect_all_manual(args.dataset_dir)
    print(f"Всего ручных образцов: {len(all_manual)}")
    print(f"Число prompt-ов: {len(args.prompts)}")

    all_rows = []

    if args.kfold:
        with open(args.split, encoding="utf-8") as f:
            splits = json.load(f)

        all_samples_list = collect_all_manual_list(args.dataset_dir)

        for prompt in args.prompts:
            print(f"\n{'=' * 80}")
            print(f"PROMPT: {prompt}")
            print(f"{'=' * 80}")

            fold_dices = []
            fold_ious = []

            for fold_name, fold_data in sorted(splits.items()):
                test_indices = fold_data["test"]
                test_samples = [(all_samples_list[i][0], all_samples_list[i][1]) for i in test_indices]

                print(f"\n--- {fold_name} ({len(test_samples)} test) ---")
                results = evaluate_sam3_on_samples(processor, test_samples, prompt)

                dices = [d for d, _ in results]
                ious = [io for _, io in results]

                mean_dice = float(np.mean(dices))
                mean_iou = float(np.mean(ious))
                std_dice = float(np.std(dices))
                std_iou = float(np.std(ious))

                fold_dices.append(mean_dice)
                fold_ious.append(mean_iou)

                print(f"  Mean Dice={mean_dice:.4f}±{std_dice:.4f} IoU={mean_iou:.4f}±{std_iou:.4f}")

                all_rows.append(
                    {
                        "model": "sam3_text_zeroshot",
                        "prompt": prompt,
                        "split_type": "kfold",
                        "fold": fold_name,
                        "dice_mean": mean_dice,
                        "dice_std": std_dice,
                        "iou_mean": mean_iou,
                        "iou_std": std_iou,
                        "n": len(test_samples),
                    }
                )

            print(f"\n{'-' * 80}")
            print(
                f"K-fold summary for prompt='{prompt}': "
                f"Dice={np.mean(fold_dices):.4f}±{np.std(fold_dices, ddof=1):.4f}, "
                f"IoU={np.mean(fold_ious):.4f}±{np.std(fold_ious, ddof=1):.4f}"
            )

            all_rows.append(
                {
                    "model": "sam3_text_zeroshot",
                    "prompt": prompt,
                    "split_type": "kfold_summary",
                    "fold": "all",
                    "dice_mean": float(np.mean(fold_dices)),
                    "dice_std": float(np.std(fold_dices, ddof=1)) if len(fold_dices) > 1 else 0.0,
                    "iou_mean": float(np.mean(fold_ious)),
                    "iou_std": float(np.std(fold_ious, ddof=1)) if len(fold_ious) > 1 else 0.0,
                    "n": len(fold_dices),
                }
            )

    else:
        with open(args.split, encoding="utf-8") as f:
            split_data = json.load(f)

        test_paths = split_data["test"]
        test_samples = []

        for p in test_paths:
            nk = normalize_key(p)
            if nk in all_manual:
                test_samples.append(all_manual[nk])
            else:
                print(f"  WARN: not found: {nk}")

        print(f"Тестовых: {len(test_samples)}")

        summary_rows = []

        for prompt in args.prompts:
            print(f"\n{'=' * 80}")
            print(f"PROMPT: {prompt}")
            print(f"{'=' * 80}")

            results = evaluate_sam3_on_samples(processor, test_samples, prompt)
            dices = [d for d, _ in results]
            ious = [io for _, io in results]

            row = {
                "model": "sam3_text_zeroshot",
                "prompt": prompt,
                "split_type": "single",
                "fold": "all",
                "dice_mean": float(np.mean(dices)),
                "dice_std": float(np.std(dices)),
                "iou_mean": float(np.mean(ious)),
                "iou_std": float(np.std(ious)),
                "n": len(dices),
            }
            all_rows.append(row)
            summary_rows.append(row)

            print(
                f"SAM 3 text zero-shot | prompt='{prompt}'\n"
                f"  Dice = {row['dice_mean']:.4f} ± {row['dice_std']:.4f}\n"
                f"  IoU  = {row['iou_mean']:.4f} ± {row['iou_std']:.4f}\n"
                f"  N    = {row['n']}"
            )

        print(f"\n{'=' * 80}")
        print("SUMMARY BY PROMPT")
        print(f"{'=' * 80}")
        for row in sorted(summary_rows, key=lambda x: (-x["dice_mean"], -x["iou_mean"])):
            print(
                f"{row['prompt']:<32} "
                f"Dice={row['dice_mean']:.4f}±{row['dice_std']:.4f} "
                f"IoU={row['iou_mean']:.4f}±{row['iou_std']:.4f}"
            )

        best = sorted(summary_rows, key=lambda x: (-x["dice_mean"], -x["iou_mean"]))[0]
        print(f"\nBEST PROMPT: {best['prompt']}")
        print(f"  Dice={best['dice_mean']:.4f}±{best['dice_std']:.4f} IoU={best['iou_mean']:.4f}±{best['iou_std']:.4f}")

    csv_path = args.output_csv or Path("output/kfold/results/sam3_text_prompt_results.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "prompt",
                "split_type",
                "fold",
                "dice_mean",
                "dice_std",
                "iou_mean",
                "iou_std",
                "n",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nCSV: {csv_path}")


if __name__ == "__main__":
    main()
