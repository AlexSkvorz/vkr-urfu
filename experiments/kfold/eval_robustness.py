"""
kfold_degtta_eval.py

5-fold evaluation для top-3 методов:
    1) SegFormer
    2) SAM3 text
    3) SAM3 guided by fold-trained SegFormer bbox

Считаются режимы:
    - clean
    - tta_clean
    - degradation
    - tta_degradation

Результаты:
    output_kfold/results/kfold_degtta_results.csv
    output_kfold/results/kfold_degtta_summary.csv
    output_kfold/results/kfold_degtta_pvalues.csv

Важно:
- SegFormer обучается 1 раз на каждый fold.
- Никакого дополнительного переобучения под degradation / TTA нет.
- Guided SAM3 использует именно fold-trained SegFormer helper.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from itertools import combinations
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from scipy import stats
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation

sys.path.insert(0, str(Path("external/sam3").resolve()))

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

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

TOP_MODELS = ["segformer", "sam3", "sam3_guided"]
DEFAULT_DEGRADATIONS = [
    "gaussian_noise",
    "glare",
    "blur",
    "low_contrast",
    "color_shift",
]

SAM3_CHECKPOINT = "weights/sam3_modelscope/facebook/sam3/sam3.pt"
SAM3_PROMPT = "the belly section of a newt"

SEGFORMER_CHECKPOINT_DIRNAME = "checkpoints_degtta"

# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------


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


def collect_manual_samples(dataset_dir: Path):
    """Возвращает list of (image_path, points, species)."""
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


def load_synthetic_samples(
    synth_dir=Path("dataset/synthetic"),
    annot_dir=Path("dataset/synthetic_annotated"),
):
    masks_dir = annot_dir / "masks"
    if not masks_dir.exists():
        print("  Синтетические маски не найдены, пропускаем")
        return []

    samples = []
    for mask_path in sorted(masks_dir.glob("*_mask.png")):
        stem = mask_path.stem.replace("_mask", "")
        image_path = synth_dir / f"{stem}.png"
        if not image_path.exists():
            continue
        samples.append((image_path, mask_path, "synthetic"))

    print(f"  Синтетических образцов: {len(samples)}")
    return samples


def load_pseudo_real_samples(
    annot_dir=Path("dataset/real_annotated"),
    image_dir=Path("dataset/dataset_raw/all_images"),
):
    masks_dir = annot_dir / "masks"
    if not masks_dir.exists():
        print("  Pseudo-real маски не найдены, пропускаем")
        return []

    samples = []
    for mask_path in sorted(masks_dir.glob("*_mask.png")):
        stem = mask_path.stem.replace("_mask", "")
        image_path = None
        for ext in IMAGE_EXTENSIONS:
            candidate = image_dir / f"{stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break
        if image_path is None:
            continue
        samples.append((image_path, mask_path, "pseudo_real"))

    print(f"  Pseudo-real образцов: {len(samples)}")
    return samples


def make_mask_from_polygon(points, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


# ---------------------------------------------------------------------------
# K-fold split
# ---------------------------------------------------------------------------


def create_kfold_splits(samples, n_folds=5, seed=42):
    rng = random.Random(seed)
    by_species = {}
    for i, (_, _, species) in enumerate(samples):
        by_species.setdefault(species, []).append(i)

    for sp in by_species:
        rng.shuffle(by_species[sp])

    folds_indices = [[] for _ in range(n_folds)]
    for _, indices in by_species.items():
        for i, idx in enumerate(indices):
            folds_indices[i % n_folds].append(idx)

    splits = []
    for fold_idx in range(n_folds):
        test_indices = folds_indices[fold_idx]
        train_indices = []
        for other_fold in range(n_folds):
            if other_fold != fold_idx:
                train_indices.extend(folds_indices[other_fold])
        splits.append((train_indices, test_indices))

    return splits


def load_existing_kfold_splits(splits_path: Path):
    with open(splits_path, encoding="utf-8") as f:
        data = json.load(f)

    splits = []
    for fold_name in sorted(data.keys(), key=lambda x: int(x.split("_")[1])):
        train_idx = data[fold_name]["train"]
        test_idx = data[fold_name]["test"]
        splits.append((train_idx, test_idx))

    return splits


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class NewtDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path = sample[0]

        with Image.open(image_path) as pil_img:
            image = np.array(ImageOps.exif_transpose(pil_img).convert("RGB"))

        h, w = image.shape[:2]

        if isinstance(sample[1], Path) and str(sample[1]).endswith("_mask.png"):
            mask_img = cv2.imread(str(sample[1]), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask_img, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)
        else:
            mask = make_mask_from_polygon(sample[1], h, w).astype(np.float32)

        if self.transform:
            aug = self.transform(image=image, mask=mask)
            return aug["image"], aug["mask"].unsqueeze(0)

        image_t = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        return image_t, torch.from_numpy(mask).unsqueeze(0)


# ---------------------------------------------------------------------------
# Аугментации
# ---------------------------------------------------------------------------


def build_transforms(img_size):
    normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    train_tf = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.3),
            A.Affine(
                scale=(0.8, 1.2),
                translate_percent=(-0.05, 0.05),
                rotate=(-25, 25),
                border_mode=cv2.BORDER_REFLECT101,
                p=0.5,
            ),
            A.RandomBrightnessContrast(p=0.4),
            A.ColorJitter(p=0.3),
            A.GaussianBlur(blur_limit=5, p=0.2),
            normalize,
            ToTensorV2(),
        ]
    )

    val_tf = A.Compose(
        [
            A.Resize(img_size, img_size),
            normalize,
            ToTensorV2(),
        ]
    )

    return train_tf, val_tf


# ---------------------------------------------------------------------------
# Модель SegFormer
# ---------------------------------------------------------------------------


def build_segformer(device):
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True,
    )
    return model.to(device)


def forward_logits_segformer(model, images, img_size):
    outputs = model(pixel_values=images)
    logits = outputs.logits
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)

    logits = F.interpolate(
        logits,
        size=(img_size, img_size),
        mode="bilinear",
        align_corners=False,
    )
    return logits


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------


def dice_score(preds, targets, eps=1e-6):
    p = preds.reshape(-1)
    t = targets.reshape(-1)
    inter = (p * t).sum()
    return float((2 * inter + eps) / (p.sum() + t.sum() + eps))


def iou_score(preds, targets, eps=1e-6):
    p = preds.reshape(-1)
    t = targets.reshape(-1)
    inter = (p * t).sum()
    union = p.sum() + t.sum() - inter
    return float((inter + eps) / (union + eps))


# ---------------------------------------------------------------------------
# Обучение SegFormer одного fold
# ---------------------------------------------------------------------------


def train_segformer_fold(train_samples, val_samples, device, args, checkpoint_path: Path):
    if checkpoint_path.exists() and not args.force_retrain:
        print(f"    Загружаем готовый fold checkpoint: {checkpoint_path}")
        model = build_segformer(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        return model, checkpoint.get("best_val_dice", float("nan"))

    img_size = args.img_size
    model = build_segformer(device)

    train_tf, val_tf = build_transforms(img_size)

    train_loader = DataLoader(
        NewtDataset(train_samples, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        NewtDataset(val_samples, val_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    dice_loss_fn = smp.losses.DiceLoss(mode="binary")
    bce_fn = nn.BCEWithLogitsLoss()

    def criterion(logits, targets):
        return 0.6 * dice_loss_fn(logits, targets) + 0.4 * bce_fn(logits, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_dice = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = forward_logits_segformer(model, images, img_size)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        dice_vals = []

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = forward_logits_segformer(model, images, img_size)
                preds = (torch.sigmoid(logits) > 0.5).float()
                dice_vals.append(dice_score(preds, masks))

        val_dice = float(np.mean(dice_vals))
        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "best_val_dice": best_dice,
        },
        checkpoint_path,
    )

    return model, best_dice


# ---------------------------------------------------------------------------
# Деградации
# ---------------------------------------------------------------------------


def apply_gaussian_noise(image: np.ndarray) -> np.ndarray:
    var = 0.01
    noise = np.random.normal(0, var**0.5, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) / 255.0 + noise
    return np.clip(noisy * 255, 0, 255).astype(np.uint8)


def apply_glare(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    intensity = 0.6
    glare = np.zeros((h, w), dtype=np.float32)
    cx = w // 2 + np.random.randint(-w // 4, w // 4)
    cy = h // 2 + np.random.randint(-h // 4, h // 4)
    radius = min(h, w) // 4
    cv2.circle(glare, (cx, cy), radius, intensity, -1)
    glare = cv2.GaussianBlur(glare, (0, 0), radius // 2)
    result = image.astype(np.float32) / 255.0 + glare[:, :, np.newaxis]
    return np.clip(result * 255, 0, 255).astype(np.uint8)


def apply_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (9, 9), 0)


def apply_low_contrast(image: np.ndarray) -> np.ndarray:
    factor = 0.4
    mean = image.mean()
    result = (image.astype(np.float32) - mean) * factor + mean
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_color_shift(image: np.ndarray) -> np.ndarray:
    shift = 40
    delta = np.array(
        [np.random.randint(-shift, shift), np.random.randint(-shift, shift), np.random.randint(-shift, shift)],
        dtype=np.int16,
    )
    result = image.astype(np.int16) + delta[np.newaxis, np.newaxis, :]
    return np.clip(result, 0, 255).astype(np.uint8)


DEGRADATION_FUNCS = {
    "gaussian_noise": apply_gaussian_noise,
    "glare": apply_glare,
    "blur": apply_blur,
    "low_contrast": apply_low_contrast,
    "color_shift": apply_color_shift,
}


def apply_degradation(image_np: np.ndarray, degradation_name: str) -> np.ndarray:
    if degradation_name not in DEGRADATION_FUNCS:
        raise ValueError(f"Unknown degradation: {degradation_name}")
    return DEGRADATION_FUNCS[degradation_name](image_np)


# ---------------------------------------------------------------------------
# TTA helpers
# ---------------------------------------------------------------------------

TTA_MODES = ["none", "hflip", "vflip", "hvflip"]


def apply_spatial_tta_image(image_np: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return image_np
    if mode == "hflip":
        return np.ascontiguousarray(image_np[:, ::-1])
    if mode == "vflip":
        return np.ascontiguousarray(image_np[::-1, :])
    if mode == "hvflip":
        return np.ascontiguousarray(image_np[::-1, ::-1])

    raise ValueError(f"Unknown TTA mode: {mode}")


def invert_spatial_tta_mask(mask_np: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return mask_np
    if mode == "hflip":
        return np.ascontiguousarray(mask_np[:, ::-1])
    if mode == "vflip":
        return np.ascontiguousarray(mask_np[::-1, :])
    if mode == "hvflip":
        return np.ascontiguousarray(mask_np[::-1, ::-1])

    raise ValueError(f"Unknown TTA mode: {mode}")


# ---------------------------------------------------------------------------
# Прогноз SegFormer
# ---------------------------------------------------------------------------


def build_val_transform(img_size):
    normalize = A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            normalize,
            ToTensorV2(),
        ]
    )


def predict_segformer_prob(model, image_np: np.ndarray, device, img_size: int) -> np.ndarray:
    val_tf = build_val_transform(img_size)
    h, w = image_np.shape[:2]

    aug = val_tf(image=image_np)
    input_tensor = aug["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = forward_logits_segformer(model, input_tensor, img_size)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob.astype(np.float32)


def predict_segformer_prob_tta(model, image_np: np.ndarray, device, img_size: int) -> np.ndarray:
    probs = []
    for mode in TTA_MODES:
        aug_img = apply_spatial_tta_image(image_np, mode)
        prob_aug = predict_segformer_prob(model, aug_img, device, img_size)
        prob_restored = invert_spatial_tta_mask(prob_aug, mode)
        probs.append(prob_restored)

    return np.mean(np.stack(probs, axis=0), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# SAM3 helpers
# ---------------------------------------------------------------------------


def build_sam3_processor():
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=SAM3_CHECKPOINT,
        load_from_HF=False,
    )
    processor = Sam3Processor(model)
    return processor


def sam3_text_prob(sam_processor, image_np: np.ndarray, device) -> np.ndarray:
    img = Image.fromarray(image_np)
    h, w = image_np.shape[:2]

    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = sam_processor.set_image(img)
            output = sam_processor.set_text_prompt(state=state, prompt=SAM3_PROMPT)
    else:
        state = sam_processor.set_image(img)
        output = sam_processor.set_text_prompt(state=state, prompt=SAM3_PROMPT)

    masks = output["masks"]
    scores = output["scores"]

    if len(scores) == 0:
        return np.zeros((h, w), dtype=np.float32)

    best_idx = scores.argmax().item()
    pred = masks[best_idx, 0].detach().cpu().numpy().astype(np.float32)

    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

    return pred


def sam3_text_prob_tta(sam_processor, image_np: np.ndarray, device) -> np.ndarray:
    probs = []
    for mode in TTA_MODES:
        aug_img = apply_spatial_tta_image(image_np, mode)
        prob_aug = sam3_text_prob(sam_processor, aug_img, device)
        prob_restored = invert_spatial_tta_mask(prob_aug, mode)
        probs.append(prob_restored)

    return np.mean(np.stack(probs, axis=0), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Guided SAM3 helpers
# format for add_geometric_prompt:
# [center_x, center_y, width, height] normalized to [0, 1]
# ---------------------------------------------------------------------------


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


def sam3_guided_prob(
    segformer_model,
    sam_processor,
    image_np: np.ndarray,
    device,
    img_size: int,
    threshold: float,
    box_pad_ratio: float,
) -> np.ndarray:
    helper_prob = predict_segformer_prob(segformer_model, image_np, device, img_size)
    helper_mask = (helper_prob > threshold).astype(np.uint8)
    box = mask_to_box(helper_mask, pad_ratio=box_pad_ratio)

    h, w = image_np.shape[:2]
    if box is None:
        return np.zeros((h, w), dtype=np.float32)

    img = Image.fromarray(image_np)

    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = sam_processor.set_image(img)
            output = sam_processor.add_geometric_prompt(
                box=box,
                label=True,
                state=state,
            )
    else:
        state = sam_processor.set_image(img)
        output = sam_processor.add_geometric_prompt(
            box=box,
            label=True,
            state=state,
        )

    masks = output["masks"]
    scores = output["scores"]

    if len(scores) == 0:
        return np.zeros((h, w), dtype=np.float32)

    best_idx = scores.argmax().item()
    pred = masks[best_idx, 0].detach().cpu().numpy().astype(np.float32)

    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

    return pred


def sam3_guided_prob_tta(
    segformer_model,
    sam_processor,
    image_np: np.ndarray,
    device,
    img_size: int,
    threshold: float,
    box_pad_ratio: float,
) -> np.ndarray:
    probs = []
    for mode in TTA_MODES:
        aug_img = apply_spatial_tta_image(image_np, mode)
        prob_aug = sam3_guided_prob(
            segformer_model=segformer_model,
            sam_processor=sam_processor,
            image_np=aug_img,
            device=device,
            img_size=img_size,
            threshold=threshold,
            box_pad_ratio=box_pad_ratio,
        )
        prob_restored = invert_spatial_tta_mask(prob_aug, mode)
        probs.append(prob_restored)

    return np.mean(np.stack(probs, axis=0), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Оценка одного режима
# ---------------------------------------------------------------------------


def evaluate_condition(
    segformer_model,
    sam_processor,
    test_samples,
    device,
    img_size: int,
    threshold: float,
    degradation_name: str | None,
    use_tta: bool,
    box_pad_ratio: float,
):
    model_results = {m: [] for m in TOP_MODELS}

    for image_path, points, _ in tqdm(test_samples, leave=False):
        with Image.open(image_path) as pil:
            image_np = np.array(ImageOps.exif_transpose(pil).convert("RGB"))

        if degradation_name is not None:
            image_np = apply_degradation(image_np, degradation_name)

        h, w = image_np.shape[:2]
        gt_mask = make_mask_from_polygon(points, h, w).astype(np.float32)
        gt_t = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0)

        # SegFormer
        if use_tta:
            seg_prob = predict_segformer_prob_tta(segformer_model, image_np, device, img_size)
        else:
            seg_prob = predict_segformer_prob(segformer_model, image_np, device, img_size)
        seg_pred = (seg_prob > threshold).astype(np.float32)
        seg_t = torch.from_numpy(seg_pred).unsqueeze(0).unsqueeze(0)
        model_results["segformer"].append((dice_score(seg_t, gt_t), iou_score(seg_t, gt_t)))

        # SAM3 text
        if use_tta:
            sam_prob = sam3_text_prob_tta(sam_processor, image_np, device)
        else:
            sam_prob = sam3_text_prob(sam_processor, image_np, device)
        sam_pred = (sam_prob > threshold).astype(np.float32)
        sam_t = torch.from_numpy(sam_pred).unsqueeze(0).unsqueeze(0)
        model_results["sam3"].append((dice_score(sam_t, gt_t), iou_score(sam_t, gt_t)))

        # Guided SAM3
        if use_tta:
            guided_prob = sam3_guided_prob_tta(
                segformer_model=segformer_model,
                sam_processor=sam_processor,
                image_np=image_np,
                device=device,
                img_size=img_size,
                threshold=threshold,
                box_pad_ratio=box_pad_ratio,
            )
        else:
            guided_prob = sam3_guided_prob(
                segformer_model=segformer_model,
                sam_processor=sam_processor,
                image_np=image_np,
                device=device,
                img_size=img_size,
                threshold=threshold,
                box_pad_ratio=box_pad_ratio,
            )
        guided_pred = (guided_prob > threshold).astype(np.float32)
        guided_t = torch.from_numpy(guided_pred).unsqueeze(0).unsqueeze(0)
        model_results["sam3_guided"].append((dice_score(guided_t, gt_t), iou_score(guided_t, gt_t)))

    return model_results


# ---------------------------------------------------------------------------
# Аргументы
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="K-fold degradation + TTA eval for top-3 models")
    p.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    p.add_argument("--splits-path", type=Path, default=Path("output_kfold/kfold_splits.json"))
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--box-pad-ratio", type=float, default=0.08)
    p.add_argument("--output-dir", type=Path, default=Path("output_kfold"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--degradations", nargs="+", default=DEFAULT_DEGRADATIONS)
    p.add_argument("--force-retrain", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = args.output_dir / SEGFORMER_CHECKPOINT_DIRNAME
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print("Загрузка данных...")
    all_samples = collect_manual_samples(args.dataset_dir)
    print(f"Всего ручных образцов: {len(all_samples)}")

    if args.splits_path.exists():
        print(f"Используем существующие split'ы: {args.splits_path}")
        splits = load_existing_kfold_splits(args.splits_path)
    else:
        print("Готовых split'ов нет, создаем новые")
        splits = create_kfold_splits(all_samples, args.n_folds, args.seed)
        splits_data = {
            f"fold_{i + 1}": {"train": train_idx, "test": test_idx} for i, (train_idx, test_idx) in enumerate(splits)
        }
        with open(args.splits_path, "w", encoding="utf-8") as f:
            json.dump(splits_data, f, indent=2)

    for i, (train_idx, test_idx) in enumerate(splits):
        print(f"  Fold {i + 1}: train={len(train_idx)}, test={len(test_idx)}")

    print("Загрузка SAM3...")
    sam_processor = build_sam3_processor()

    rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
        print(f"\n{'=' * 70}")
        print(f"FOLD {fold_idx}/{len(splits)}")
        print(f"{'=' * 70}")

        train_samples = [all_samples[i] for i in train_idx]
        test_samples = [all_samples[i] for i in test_idx]

        rng = random.Random(args.seed + fold_idx - 1)
        rng.shuffle(train_samples)
        n_val = max(1, int(len(train_samples) * 0.1))
        val_samples = train_samples[:n_val]
        train_samples_actual = train_samples[n_val:]

        synth_samples = load_synthetic_samples()
        pseudo_real_samples = load_pseudo_real_samples()
        train_with_extra = train_samples_actual + synth_samples + pseudo_real_samples

        print(
            f"  Train: {len(train_samples_actual)} manual + "
            f"{len(synth_samples)} synth + {len(pseudo_real_samples)} pseudo = "
            f"{len(train_with_extra)} total"
        )
        print(f"  Val: {len(val_samples)}, Test: {len(test_samples)}")

        segformer_ckpt = checkpoints_dir / f"segformer_fold_{fold_idx}.pt"
        segformer_model, best_val_dice = train_segformer_fold(
            train_samples=train_with_extra,
            val_samples=val_samples,
            device=device,
            args=args,
            checkpoint_path=segformer_ckpt,
        )
        print(f"  SegFormer best val Dice: {best_val_dice:.4f}")

        eval_configs = [
            {"eval_mode": "clean", "degradation_name": "none", "use_tta": False},
            {"eval_mode": "tta_clean", "degradation_name": "none", "use_tta": True},
        ]
        for degradation_name in args.degradations:
            eval_configs.append(
                {
                    "eval_mode": "degradation",
                    "degradation_name": degradation_name,
                    "use_tta": False,
                }
            )
            eval_configs.append(
                {
                    "eval_mode": "tta_degradation",
                    "degradation_name": degradation_name,
                    "use_tta": True,
                }
            )

        for cfg in eval_configs:
            print(f"  -> mode={cfg['eval_mode']}, degradation={cfg['degradation_name']}, tta={cfg['use_tta']}")

            condition_results = evaluate_condition(
                segformer_model=segformer_model,
                sam_processor=sam_processor,
                test_samples=test_samples,
                device=device,
                img_size=args.img_size,
                threshold=args.threshold,
                degradation_name=None if cfg["degradation_name"] == "none" else cfg["degradation_name"],
                use_tta=cfg["use_tta"],
                box_pad_ratio=args.box_pad_ratio,
            )

            for model_name in TOP_MODELS:
                dice_vals = [d for d, _ in condition_results[model_name]]
                iou_vals = [i for _, i in condition_results[model_name]]
                mean_dice = float(np.mean(dice_vals))
                mean_iou = float(np.mean(iou_vals))

                print(f"     {model_name:12s} | Dice={mean_dice:.4f} | IoU={mean_iou:.4f}")

                rows.append(
                    {
                        "model": model_name,
                        "fold": fold_idx,
                        "eval_mode": cfg["eval_mode"],
                        "degradation_name": cfg["degradation_name"],
                        "dice_mean": mean_dice,
                        "iou_mean": mean_iou,
                        "n_test": len(test_samples),
                    }
                )

        del segformer_model
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Detailed CSV
    # -----------------------------------------------------------------------
    results_path = results_dir / "kfold_degtta_results.csv"
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "fold",
                "eval_mode",
                "degradation_name",
                "dice_mean",
                "iou_mean",
                "n_test",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    # -----------------------------------------------------------------------
    # Summary CSV
    # -----------------------------------------------------------------------
    grouped = {}
    for row in rows:
        key = (row["model"], row["eval_mode"], row["degradation_name"])
        grouped.setdefault(key, {"dice": [], "iou": []})
        grouped[key]["dice"].append(float(row["dice_mean"]))
        grouped[key]["iou"].append(float(row["iou_mean"]))

    summary_rows = []
    for (model_name, eval_mode, degradation_name), metrics in sorted(grouped.items()):
        dices = metrics["dice"]
        ious = metrics["iou"]

        mean_d = np.mean(dices)
        std_d = np.std(dices, ddof=1)
        mean_i = np.mean(ious)
        std_i = np.std(ious, ddof=1)

        t_val = stats.t.ppf(0.975, df=len(dices) - 1)
        ci_d = t_val * std_d / np.sqrt(len(dices))
        ci_i = t_val * std_i / np.sqrt(len(ious))

        summary_rows.append(
            {
                "model": model_name,
                "eval_mode": eval_mode,
                "degradation_name": degradation_name,
                "dice_mean": mean_d,
                "dice_std": std_d,
                "dice_ci95": ci_d,
                "iou_mean": mean_i,
                "iou_std": std_i,
                "iou_ci95": ci_i,
            }
        )

    summary_path = results_dir / "kfold_degtta_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "eval_mode",
                "degradation_name",
                "dice_mean",
                "dice_std",
                "dice_ci95",
                "iou_mean",
                "iou_std",
                "iou_ci95",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # -----------------------------------------------------------------------
    # Pairwise p-values within same eval_mode / degradation
    # -----------------------------------------------------------------------
    pvalue_rows = []

    grouped_rows = {}
    for row in rows:
        key = (row["eval_mode"], row["degradation_name"])
        grouped_rows.setdefault(key, {})
        grouped_rows[key].setdefault(row["model"], [])
        grouped_rows[key][row["model"]].append(float(row["dice_mean"]))

    for (eval_mode, degradation_name), by_model in sorted(grouped_rows.items()):
        valid_models = sorted([m for m in by_model if len(by_model[m]) >= 2])

        for m1, m2 in combinations(valid_models, 2):
            d1 = by_model[m1]
            d2 = by_model[m2]

            if len(d1) != len(d2):
                continue

            t_stat, p_val = stats.ttest_rel(d1, d2)
            diff = float(np.mean(d1) - np.mean(d2))
            sig = "ДА" if p_val < 0.05 else "НЕТ"

            pvalue_rows.append(
                {
                    "eval_mode": eval_mode,
                    "degradation_name": degradation_name,
                    "model_1": m1,
                    "model_2": m2,
                    "dice_diff": diff,
                    "t_stat": t_stat,
                    "p_value": p_val,
                    "significant_005": sig,
                }
            )

    pval_path = results_dir / "kfold_degtta_pvalues.csv"
    with open(pval_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "eval_mode",
                "degradation_name",
                "model_1",
                "model_2",
                "dice_diff",
                "t_stat",
                "p_value",
                "significant_005",
            ],
        )
        writer.writeheader()
        writer.writerows(pvalue_rows)

    print("\nРезультаты сохранены:")
    print(f"  Детально: {results_path}")
    print(f"  Сводка:   {summary_path}")
    print(f"  p-values: {pval_path}")


if __name__ == "__main__":
    main()
