"""
Визуальное сравнение top-3 моделей:
- SegFormer-B2
- SAM 3 (текстовый промпт)
- SAM 3 (геометрический промпт)

Сетка 4×4:
    строки:
        1) Оригинал + GT
        2) SegFormer-B2
        3) SAM 3 (текстовый промпт)
        4) SAM 3 (геометрический промпт)
    столбцы:
        Clean / Размытие / Низкий контраст / Гауссов шум

Запуск:
    uv run python models_stage_3/gen_stage3_top3_visual.py
    uv run python models_stage_3/gen_stage3_top3_visual.py --image-idx 5
    uv run python models_stage_3/gen_stage3_top3_visual.py --image-idx random
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from plotly.subplots import make_subplots
from transformers import SegformerForSemanticSegmentation

sys.path.insert(0, str(Path("external/sam3").resolve()))

# ── Настройки ─────────────────────────────────────────────────
SPLIT_PATH = "output/split.json"
DATASET_DIR = "dataset"
IMG_SIZE = 512

SEGFORMER_CKPT = "output/segformer_nvidia_mit-b2_best.pt"
SAM3_CKPT = "weights/sam3_modelscope/facebook/sam3/sam3.pt"
SAM3_PROMPT = "the belly section of a newt"

NORMALIZE = A.Normalize(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)


# ── Деградации ────────────────────────────────────────────────
def apply_blur(image, ksize=9):
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def apply_low_contrast(image, factor=0.4):
    mean = image.mean()
    result = (image.astype(np.float32) - mean) * factor + mean
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_gaussian_noise(image, var=0.01):
    noise = np.random.normal(0, var**0.5, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) / 255.0 + noise
    return np.clip(noisy * 255, 0, 255).astype(np.uint8)


CONDITIONS = {
    "Clean": None,
    "Размытие": apply_blur,
    "Низкий контраст": apply_low_contrast,
    "Гауссов шум": apply_gaussian_noise,
}


# ── Утилиты ───────────────────────────────────────────────────
def parse_vgg_json(json_path):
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


def find_image_and_mask(image_path_str, dataset_dir):
    image_path = Path(image_path_str)

    if not image_path.exists():
        for base in [Path(dataset_dir), Path(".")]:
            candidate = base / image_path
            if candidate.exists():
                image_path = candidate
                break

    if not image_path.exists():
        return None, None, None

    folder = image_path.parent
    json_path = folder / "annotations_vgg.json"
    if not json_path.exists():
        return None, None, None

    annotations = parse_vgg_json(json_path)
    points = None

    for key, pts in annotations.items():
        if image_path.name in key or key in image_path.name or Path(key).stem == image_path.stem:
            points = pts
            break

    if points is None:
        return None, None, None

    img = np.array(ImageOps.exif_transpose(Image.open(image_path)).convert("RGB"))
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32).reshape(-1, 1, 2)], 1)

    return img, mask, str(image_path)


def overlay_mask(image, mask, color=(0, 255, 0), alpha=0.4):
    img = image.copy()
    overlay = img.copy()
    overlay[mask > 0.5] = color
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def dice_score(pred, gt):
    p = pred.flatten()
    g = gt.flatten()
    inter = (p * g).sum()
    return float((2 * inter + 1e-6) / (p.sum() + g.sum() + 1e-6))


# ── BBox из SegFormer mask для SAM3 геометрического промпта ──
def mask_to_box(mask: np.ndarray, pad_ratio: float = 0.08):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    h, w = mask.shape
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1

    pad_x = max(1, int(bw * pad_ratio))
    pad_y = max(1, int(bh * pad_ratio))

    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(w - 1, int(x2 + pad_x))
    y2 = min(h - 1, int(y2 + pad_y))

    box_w = x2 - x1 + 1
    box_h = y2 - y1 + 1
    cx = x1 + box_w / 2.0
    cy = y1 + box_h / 2.0

    cx /= w
    cy /= h
    box_w /= w
    box_h /= h

    return [float(cx), float(cy), float(box_w), float(box_h)]


# ── SegFormer ─────────────────────────────────────────────────
def load_segformer(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def predict_segformer(model, image_np, device, img_size=IMG_SIZE):
    tf = A.Compose(
        [
            A.Resize(img_size, img_size),
            NORMALIZE,
            ToTensorV2(),
        ]
    )
    x = tf(image=image_np)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(pixel_values=x).logits
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        logits = F.interpolate(
            logits,
            (img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )
        pred = (torch.sigmoid(logits) > 0.5).float()[0, 0].cpu().numpy()

    pred_full = cv2.resize(
        pred,
        (image_np.shape[1], image_np.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return pred_full


# ── SAM 3 ─────────────────────────────────────────────────────
def load_sam3(ckpt_path):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        load_from_HF=False,
    )
    return Sam3Processor(model)


def predict_sam3_text(processor, image_np, device):
    pil = Image.fromarray(image_np)
    h, w = image_np.shape[:2]

    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(pil)
            output = processor.set_text_prompt(state=state, prompt=SAM3_PROMPT)
    else:
        state = processor.set_image(pil)
        output = processor.set_text_prompt(state=state, prompt=SAM3_PROMPT)

    masks = output["masks"]
    scores = output["scores"]

    if len(scores) == 0:
        return np.zeros((h, w), dtype=np.float32)

    pred = masks[scores.argmax().item(), 0].cpu().numpy()
    pred_bin = (pred > 0.5).astype(np.float32)

    if pred_bin.shape != (h, w):
        pred_bin = cv2.resize(pred_bin, (w, h), interpolation=cv2.INTER_NEAREST)

    return pred_bin


def predict_sam3_geometric(processor, image_np, seg_mask, device):
    pil = Image.fromarray(image_np)
    h, w = image_np.shape[:2]

    box = mask_to_box(seg_mask.astype(np.uint8), pad_ratio=0.08)
    if box is None:
        return np.zeros((h, w), dtype=np.float32)

    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(pil)
            output = processor.add_geometric_prompt(
                box=box,
                label=True,
                state=state,
            )
    else:
        state = processor.set_image(pil)
        output = processor.add_geometric_prompt(
            box=box,
            label=True,
            state=state,
        )

    masks = output["masks"]
    scores = output["scores"]

    if len(scores) == 0:
        return np.zeros((h, w), dtype=np.float32)

    pred = masks[scores.argmax().item(), 0].cpu().numpy()
    pred_bin = (pred > 0.5).astype(np.float32)

    if pred_bin.shape != (h, w):
        pred_bin = cv2.resize(pred_bin, (w, h), interpolation=cv2.INTER_NEAREST)

    return pred_bin


# ── Построение фигуры ────────────────────────────────────────
def build_figure(img_orig, gt_mask, degraded_images, seg_preds, sam_text_preds, sam_geom_preds):
    cond_names = list(CONDITIONS.keys())
    n_cols = len(cond_names)
    n_rows = 4

    titles = []
    for c in cond_names:
        titles.append(f"<b>{c}</b>")
    for c in cond_names:
        titles.append(f"<b>Dice = {seg_preds[c]['dice']:.3f}</b>")
    for c in cond_names:
        titles.append(f"<b>Dice = {sam_text_preds[c]['dice']:.3f}</b>")
    for c in cond_names:
        titles.append(f"<b>Dice = {sam_geom_preds[c]['dice']:.3f}</b>")

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        vertical_spacing=0.02,
        horizontal_spacing=0.008,
    )

    size = IMG_SIZE
    gt_r = cv2.resize(gt_mask.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)

    for col_idx, cond in enumerate(cond_names):
        col = col_idx + 1
        deg_img = degraded_images[cond]
        deg_r = cv2.resize(deg_img, (size, size))

        gt_over = overlay_mask(deg_r, gt_r, (0, 200, 0), alpha=0.35)
        fig.add_trace(go.Image(z=gt_over), row=1, col=col)

        seg_mask_r = cv2.resize(seg_preds[cond]["mask"], (size, size), interpolation=cv2.INTER_NEAREST)
        seg_over = overlay_mask(deg_r, seg_mask_r, (0, 120, 255), alpha=0.4)
        fig.add_trace(go.Image(z=seg_over), row=2, col=col)

        sam_text_mask_r = cv2.resize(
            sam_text_preds[cond]["mask"],
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        )
        sam_text_over = overlay_mask(deg_r, sam_text_mask_r, (233, 30, 99), alpha=0.4)
        fig.add_trace(go.Image(z=sam_text_over), row=3, col=col)

        sam_geom_mask_r = cv2.resize(
            sam_geom_preds[cond]["mask"],
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        )
        sam_geom_over = overlay_mask(deg_r, sam_geom_mask_r, (46, 125, 50), alpha=0.4)
        fig.add_trace(go.Image(z=sam_geom_over), row=4, col=col)

    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)

    custom_annotations = list(fig.layout.annotations)

    row_labels = [
        "<b>Оригинал + GT</b>",
        "<b>SegFormer-B2</b>",
        "<b>SAM 3 (текст)</b>",
        "<b>SAM 3 (геометр.)</b>",
    ]

    row_y = [0.885, 0.635, 0.385, 0.135]

    for label, y in zip(row_labels, row_y):
        custom_annotations.append(
            dict(
                x=-0.06,
                y=y,
                xref="paper",
                yref="paper",
                text=label,
                showarrow=False,
                textangle=-90,
                font=dict(size=19, color="#2a3f5f"),
                xanchor="center",
                yanchor="middle",
                align="center",
            )
        )

    fig.update_layout(
        annotations=custom_annotations,
        width=285 * n_cols,
        height=265 * n_rows,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=125, r=20, t=55, b=20),
        font=dict(size=14, color="#2a3f5f"),
    )

    return fig


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-idx", default="random")
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--dataset-dir", default=DATASET_DIR)
    parser.add_argument("--out-dir", default="output/charts")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)

    test_paths = split["test"]
    print(f"Тестовых: {len(test_paths)}")

    if args.image_idx == "random":
        idx = random.randint(0, len(test_paths) - 1)
    else:
        idx = int(args.image_idx)

    img, gt_mask, img_path = None, None, None
    for attempt in [idx] + list(range(len(test_paths))):
        img, gt_mask, img_path = find_image_and_mask(test_paths[attempt], args.dataset_dir)
        if img is not None:
            print(f"Изображение #{attempt}: {test_paths[attempt]}")
            break

    if img is None:
        print("Не удалось найти изображение!")
        return

    gt_r = cv2.resize(
        gt_mask.astype(np.float32),
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST,
    )

    degraded_images = {}
    for cond_name, deg_fn in CONDITIONS.items():
        degraded_images[cond_name] = img.copy() if deg_fn is None else deg_fn(img)

    print("Загрузка SegFormer-B2...")
    seg_model = load_segformer(SEGFORMER_CKPT, device)

    print("Загрузка SAM 3...")
    sam_proc = load_sam3(SAM3_CKPT)

    seg_preds = {}
    sam_text_preds = {}
    sam_geom_preds = {}

    for cond_name in CONDITIONS:
        deg_img = degraded_images[cond_name]

        seg_mask = predict_segformer(seg_model, deg_img, device)
        seg_r = cv2.resize(seg_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        seg_dice = dice_score(seg_r, gt_r)
        seg_preds[cond_name] = {"mask": seg_mask, "dice": seg_dice}
        print(f"[SegFormer] {cond_name}: Dice={seg_dice:.4f}")

        sam_text_mask = predict_sam3_text(sam_proc, deg_img, device)
        sam_text_r = cv2.resize(sam_text_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        sam_text_dice = dice_score(sam_text_r, gt_r)
        sam_text_preds[cond_name] = {"mask": sam_text_mask, "dice": sam_text_dice}
        print(f"[SAM3 text] {cond_name}: Dice={sam_text_dice:.4f}")

        sam_geom_mask = predict_sam3_geometric(sam_proc, deg_img, seg_mask, device)
        sam_geom_r = cv2.resize(sam_geom_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        sam_geom_dice = dice_score(sam_geom_r, gt_r)
        sam_geom_preds[cond_name] = {"mask": sam_geom_mask, "dice": sam_geom_dice}
        print(f"[SAM3 geom] {cond_name}: Dice={sam_geom_dice:.4f}")

    del seg_model
    del sam_proc
    torch.cuda.empty_cache()

    print("\nСтрою график...")
    fig = build_figure(
        img_orig=img,
        gt_mask=gt_mask,
        degraded_images=degraded_images,
        seg_preds=seg_preds,
        sam_text_preds=sam_text_preds,
        sam_geom_preds=sam_geom_preds,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "stage3_top3_visual_comparison.png"
    fig.write_image(str(save_path), scale=2)

    print(f"\n  -> {save_path}")
    print("Готово!")


if __name__ == "__main__":
    main()
