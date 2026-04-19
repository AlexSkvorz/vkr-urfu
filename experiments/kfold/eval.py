"""
Основной stage-3 k-fold протокол: 5-fold кросс-валидация с парными t-тестами.

Сравниваются модели:
- unetpp
- deeplabv3plus
- segformer
- dinov3_frozen_linearhead
- sam3
- sam3_guided_box

Результаты:
    output/kfold/results/kfold_results.csv
    output/kfold/results/kfold_summary.csv
    output/kfold/results/kfold_pvalues.csv

Примеры запуска:
    uv run python3 experiments/kfold/eval.py
    uv run python3 experiments/kfold/eval.py --model segformer
    uv run python3 experiments/kfold/eval.py --model dinov3_frozen_linearhead --epochs 50
    uv run python3 experiments/kfold/eval.py --model sam3
    uv run python3 experiments/kfold/eval.py --model sam3_guided_box
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from transformers import AutoImageProcessor, AutoModel

# SAM 3
sys.path.insert(0, str(Path("external/sam3").resolve()))

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG", ".PNG"}

TRAINABLE_MODELS = ["unetpp", "deeplabv3plus", "segformer", "dinov3_frozen_linearhead"]
SAM3_MODELS = ["sam3", "sam3_guided_box"]
MODEL_ALIASES = {"dinov3": "dinov3_frozen_linearhead"}
ALL_MODELS = TRAINABLE_MODELS + SAM3_MODELS

DINOV3_BACKBONE_PATH = "weights/dinov3_modelscope/facebook/dinov3-vitb16-pretrain-lvd1689m"
SAM3_CHECKPOINT = "weights/sam3_modelscope/facebook/sam3/sam3.pt"
SAM3_PROMPT = "the belly section of a newt"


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
    for sp, indices in by_species.items():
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


# ---------------------------------------------------------------------------
# Dataset — стандартный (U-Net++, DeepLabV3+, SegFormer)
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
        else:
            image_t = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            return image_t, torch.from_numpy(mask).unsqueeze(0)


# ---------------------------------------------------------------------------
# Dataset — raw (DINOv3, без Normalize/ToTensor)
# ---------------------------------------------------------------------------


class NewtDatasetRaw(Dataset):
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
            image = aug["image"]
            mask = aug["mask"]
        return image, mask


class DinoCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images_np = [item[0] for item in batch]
        masks_np = [item[1] for item in batch]
        encoded = self.processor(images=images_np, return_tensors="pt")
        masks = torch.stack([torch.from_numpy(m).float().unsqueeze(0) for m in masks_np], dim=0)
        return encoded["pixel_values"], masks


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
    val_tf = A.Compose([A.Resize(img_size, img_size), normalize, ToTensorV2()])
    return train_tf, val_tf


def build_transforms_raw(img_size):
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
        ]
    )
    val_tf = A.Compose([A.Resize(img_size, img_size)])
    return train_tf, val_tf


# ---------------------------------------------------------------------------
# DINOv3 model
# ---------------------------------------------------------------------------


class DINOv3SegHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        hidden = max(128, in_channels // 4)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, x):
        return self.head(x)


class DINOv3SegModel(nn.Module):
    def __init__(self, backbone_path):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_path)
        self.processor = AutoImageProcessor.from_pretrained(backbone_path)
        for param in self.backbone.parameters():
            param.requires_grad = False
        hidden_size = self.backbone.config.hidden_size
        self.seg_head = DINOv3SegHead(hidden_size)

    def get_num_prefix_tokens(self):
        num_register_tokens = getattr(self.backbone.config, "num_register_tokens", 4)
        return 1 + int(num_register_tokens)

    def forward(self, pixel_values, out_size):
        with torch.no_grad():
            outputs = self.backbone(pixel_values=pixel_values)
        tokens = outputs.last_hidden_state
        prefix_tokens = self.get_num_prefix_tokens()
        patch_tokens = tokens[:, prefix_tokens:, :]
        bsz, num_patches, channels = patch_tokens.shape
        grid_size = int(math.sqrt(num_patches))
        feat_map = patch_tokens.transpose(1, 2).reshape(bsz, channels, grid_size, grid_size)
        logits = self.seg_head(feat_map)
        logits = F.interpolate(logits, size=(out_size, out_size), mode="bilinear", align_corners=False)
        return logits


# ---------------------------------------------------------------------------
# Модели
# ---------------------------------------------------------------------------


def build_model(model_name, device, img_size=512):
    if model_name == "unetpp":
        return smp.UnetPlusPlus(
            encoder_name="efficientnet-b4", encoder_weights="imagenet", in_channels=3, classes=1
        ).to(device)
    elif model_name == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet", in_channels=3, classes=1).to(
            device
        )
    elif model_name == "segformer":
        from transformers import SegformerForSemanticSegmentation

        return SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b2-finetuned-ade-512-512", num_labels=1, ignore_mismatched_sizes=True
        ).to(device)
    elif model_name == "dinov3_frozen_linearhead":
        return DINOv3SegModel(DINOV3_BACKBONE_PATH).to(device)
    else:
        raise ValueError(f"Unknown: {model_name}")


def forward_logits(model, images, model_name, img_size):
    if model_name == "segformer":
        outputs = model(pixel_values=images)
        logits = outputs.logits
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        logits = F.interpolate(logits, size=(img_size, img_size), mode="bilinear", align_corners=False)
    elif model_name == "dinov3_frozen_linearhead":
        logits = model(images, out_size=img_size)
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
    else:
        logits = model(images)
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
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
# Обучение одного fold
# ---------------------------------------------------------------------------


def train_fold(model_name, train_samples, val_samples, device, args):
    img_size = args.img_size
    model = build_model(model_name, device, img_size)

    if model_name == "dinov3_frozen_linearhead":
        train_tf_raw, val_tf_raw = build_transforms_raw(img_size)
        collator = DinoCollator(model.processor)
        train_loader = DataLoader(
            NewtDatasetRaw(train_samples, train_tf_raw),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collator,
        )
        val_loader = DataLoader(
            NewtDatasetRaw(val_samples, val_tf_raw),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collator,
        )
        params = model.seg_head.parameters()
        lr = 1e-3
    else:
        train_tf, val_tf = build_transforms(img_size)
        train_loader = DataLoader(
            NewtDataset(train_samples, train_tf),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            NewtDataset(val_samples, val_tf),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        params = model.parameters()
        lr = args.lr

    dice_loss_fn = smp.losses.DiceLoss(mode="binary")
    bce_fn = nn.BCEWithLogitsLoss()

    def criterion(logits, targets):
        return 0.6 * dice_loss_fn(logits, targets) + 0.4 * bce_fn(logits, targets)

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_dice = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        if model_name == "dinov3_frozen_linearhead":
            model.backbone.eval()

        for batch in train_loader:
            images, masks = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            logits = forward_logits(model, images, model_name, img_size)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        dice_vals = []
        with torch.no_grad():
            for batch in val_loader:
                images, masks = batch[0].to(device), batch[1].to(device)
                logits = forward_logits(model, images, model_name, img_size)
                preds = (torch.sigmoid(logits) > 0.5).float()
                dice_vals.append(dice_score(preds, masks))

        val_dice = np.mean(dice_vals)
        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_dice


# ---------------------------------------------------------------------------
# Оценка на тестовом fold
# ---------------------------------------------------------------------------


def evaluate_on_test(model, model_name, test_samples, device, img_size, threshold=0.5):
    results = []

    if model_name == "dinov3_frozen_linearhead":
        processor = model.processor
        for image_path, points, _ in test_samples:
            with Image.open(image_path) as pil:
                image_np = np.array(ImageOps.exif_transpose(pil).convert("RGB"))
            h, w = image_np.shape[:2]
            gt_mask = make_mask_from_polygon(points, h, w).astype(np.float32)
            gt_resized = cv2.resize(gt_mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            gt_tensor = torch.from_numpy(gt_resized).unsqueeze(0).unsqueeze(0).to(device)

            resized = cv2.resize(image_np, (img_size, img_size))
            encoded = processor(images=[resized], return_tensors="pt")
            pixel_values = encoded["pixel_values"].to(device)

            with torch.no_grad():
                logits = model(pixel_values, out_size=img_size)
                preds = (torch.sigmoid(logits) > threshold).float()

            d = dice_score(preds, gt_tensor)
            i = iou_score(preds, gt_tensor)
            results.append((d, i))
    else:
        val_tf = build_transforms(img_size)[1]
        for image_path, points, _ in test_samples:
            with Image.open(image_path) as pil:
                image_np = np.array(ImageOps.exif_transpose(pil).convert("RGB"))
            h, w = image_np.shape[:2]
            gt_mask = make_mask_from_polygon(points, h, w).astype(np.float32)
            gt_resized = cv2.resize(gt_mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            gt_tensor = torch.from_numpy(gt_resized).unsqueeze(0).unsqueeze(0).to(device)

            aug = val_tf(image=image_np)
            input_tensor = aug["image"].unsqueeze(0).to(device)

            with torch.no_grad():
                logits = forward_logits(model, input_tensor, model_name, img_size)
                preds = (torch.sigmoid(logits) > threshold).float()

            d = dice_score(preds, gt_tensor)
            i = iou_score(preds, gt_tensor)
            results.append((d, i))

    return results


# ---------------------------------------------------------------------------
# SAM 3 helpers
# ---------------------------------------------------------------------------


def build_sam3_processor(device):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=SAM3_CHECKPOINT,
        load_from_HF=False,
    )
    return Sam3Processor(model, device=str(device))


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

    return [float(cx / w), float(cy / h), float(box_w / w), float(box_h / h)]


def evaluate_sam3_text_fold(test_samples, sam_processor, device):
    results = []
    for image_path, points, _ in test_samples:
        img = Image.open(image_path)
        img = ImageOps.exif_transpose(img)
        h, w = img.size[1], img.size[0]
        gt_mask = make_mask_from_polygon(points, h, w).astype(np.float32)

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
            results.append((0.0, 0.0))
            continue

        best_idx = scores.argmax().item()
        pred = masks[best_idx, 0].detach().cpu().numpy()
        pred_binary = (pred > 0.5).astype(np.float32)
        if pred_binary.shape != gt_mask.shape:
            pred_binary = cv2.resize(pred_binary, (w, h), interpolation=cv2.INTER_NEAREST)

        gt_t = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0)
        pred_t = torch.from_numpy(pred_binary).unsqueeze(0).unsqueeze(0)
        results.append((dice_score(pred_t, gt_t), iou_score(pred_t, gt_t)))

    return results


def evaluate_sam3_guided_fold(test_samples, segformer_model, sam_processor, device, img_size, threshold=0.5, box_pad_ratio=0.08):
    results = []
    val_tf = build_transforms(img_size)[1]

    for image_path, points, _ in test_samples:
        with Image.open(image_path) as pil:
            image_np = np.array(ImageOps.exif_transpose(pil).convert("RGB"))

        h, w = image_np.shape[:2]
        gt_mask = make_mask_from_polygon(points, h, w).astype(np.float32)

        aug = val_tf(image=image_np)
        input_tensor = aug["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            logits = forward_logits(segformer_model, input_tensor, "segformer", img_size)
            helper_mask = (torch.sigmoid(logits) > threshold).float()[0, 0].cpu().numpy()
        helper_mask = cv2.resize(helper_mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        box = mask_to_box(helper_mask, pad_ratio=box_pad_ratio)
        if box is None:
            results.append((0.0, 0.0))
            continue

        pil_img = Image.fromarray(image_np)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = sam_processor.set_image(pil_img)
                output = sam_processor.add_geometric_prompt(box=box, label=True, state=state)
        else:
            state = sam_processor.set_image(pil_img)
            output = sam_processor.add_geometric_prompt(box=box, label=True, state=state)

        masks = output["masks"]
        scores = output["scores"]
        if len(scores) == 0:
            results.append((0.0, 0.0))
            continue

        best_idx = scores.argmax().item()
        pred = masks[best_idx, 0].detach().cpu().numpy()
        pred_binary = (pred > 0.5).astype(np.float32)
        if pred_binary.shape != gt_mask.shape:
            pred_binary = cv2.resize(pred_binary, (w, h), interpolation=cv2.INTER_NEAREST)

        gt_t = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0)
        pred_t = torch.from_numpy(pred_binary).unsqueeze(0).unsqueeze(0)
        results.append((dice_score(pred_t, gt_t), iou_score(pred_t, gt_t)))

    return results


# ---------------------------------------------------------------------------
# Аргументы
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="K-fold кросс-валидация")
    p.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    p.add_argument("--model", type=str, default="all", help=f"{ALL_MODELS} или 'all' или 'trainable'")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("output/kfold"))
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()



def normalize_model_name(model_name: str) -> str:
    model_name = model_name.lower()
    return MODEL_ALIASES.get(model_name, model_name)



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("Загрузка данных...")
    all_samples = collect_manual_samples(args.dataset_dir)
    print(f"Всего ручных образцов: {len(all_samples)}")

    splits = create_kfold_splits(all_samples, args.n_folds, args.seed)
    for i, (train_idx, test_idx) in enumerate(splits):
        print(f"  Fold {i + 1}: train={len(train_idx)}, test={len(test_idx)}")

    splits_data = {
        f"fold_{i + 1}": {"train": train_idx, "test": test_idx} for i, (train_idx, test_idx) in enumerate(splits)
    }
    with open(args.output_dir / "kfold_splits.json", "w") as f:
        json.dump(splits_data, f, indent=2)

    requested_model = normalize_model_name(args.model)

    if requested_model == "all":
        models_to_run = ALL_MODELS
    elif requested_model == "trainable":
        models_to_run = TRAINABLE_MODELS
    elif requested_model in ALL_MODELS:
        models_to_run = [requested_model]
    else:
        available = ALL_MODELS + sorted(MODEL_ALIASES.keys())
        raise ValueError(f"Unknown model: {args.model}. Available: {available}")

    # Загружаем существующие результаты
    csv_path = results_dir / "kfold_results.csv"
    existing_rows = []
    existing_models = set()
    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_rows.append(row)
                existing_models.add(row["model"])
        print(f"Загружены существующие результаты: {existing_models}")

    # === Основной цикл ===
    fold_results_dice = {m: [] for m in models_to_run}
    fold_results_iou = {m: [] for m in models_to_run}
    new_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        fold_num = fold_idx + 1
        print(f"\n{'=' * 60}")
        print(f"FOLD {fold_num}/{args.n_folds}")
        print(f"{'=' * 60}")

        train_samples = [all_samples[i] for i in train_idx]
        test_samples = [all_samples[i] for i in test_idx]

        rng = random.Random(args.seed + fold_idx)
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

        need_segformer_helper = any(m in models_to_run for m in ["segformer", "sam3_guided_box"])
        segformer_helper = None
        sam_processor = None

        if need_segformer_helper:
            segformer_helper, best_val_dice = train_fold("segformer", train_with_extra, val_samples, device, args)
            print(f"    Helper SegFormer best val Dice: {best_val_dice:.4f}")

        if any(m in models_to_run for m in SAM3_MODELS):
            sam_processor = build_sam3_processor(device)

        for model_name in models_to_run:
            print(f"\n  --- {model_name} ---")

            if model_name == "segformer":
                if segformer_helper is None:
                    raise RuntimeError("SegFormer helper was not initialized")
                per_image = evaluate_on_test(segformer_helper, model_name, test_samples, device, args.img_size)

            elif model_name == "sam3":
                if sam_processor is None:
                    raise RuntimeError("SAM3 processor was not initialized")
                per_image = evaluate_sam3_text_fold(test_samples, sam_processor, device)

            elif model_name == "sam3_guided_box":
                if sam_processor is None or segformer_helper is None:
                    raise RuntimeError("Guided SAM3 requires SAM3 processor and fold-trained SegFormer helper")
                per_image = evaluate_sam3_guided_fold(
                    test_samples=test_samples,
                    segformer_model=segformer_helper,
                    sam_processor=sam_processor,
                    device=device,
                    img_size=args.img_size,
                    threshold=0.5,
                    box_pad_ratio=0.08,
                )

            else:
                model, best_val_dice = train_fold(model_name, train_with_extra, val_samples, device, args)
                print(f"    Best val Dice: {best_val_dice:.4f}")
                per_image = evaluate_on_test(model, model_name, test_samples, device, args.img_size)
                del model
                torch.cuda.empty_cache()

            dice_vals = [d for d, _ in per_image]
            iou_vals = [i for _, i in per_image]
            mean_dice = np.mean(dice_vals)
            mean_iou = np.mean(iou_vals)

            fold_results_dice[model_name].append(mean_dice)
            fold_results_iou[model_name].append(mean_iou)

            print(f"    Test Dice: {mean_dice:.4f}, IoU: {mean_iou:.4f}")

            new_rows.append(
                {
                    "model": model_name,
                    "fold": fold_num,
                    "dice_mean": mean_dice,
                    "iou_mean": mean_iou,
                    "n_test": len(test_samples),
                }
            )

        if segformer_helper is not None:
            del segformer_helper
        if sam_processor is not None:
            del sam_processor
        torch.cuda.empty_cache()

    # Объединяем с существующими
    combined_rows = [r for r in existing_rows if r["model"] not in set(m for m in models_to_run)]
    combined_rows.extend(new_rows)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "fold", "dice_mean", "iou_mean", "n_test"])
        writer.writeheader()
        writer.writerows(combined_rows)

    # Собираем все результаты
    all_fold_dice = {}
    all_fold_iou = {}
    for row in combined_rows:
        m = row["model"]
        all_fold_dice.setdefault(m, []).append(float(row["dice_mean"]))
        all_fold_iou.setdefault(m, []).append(float(row["iou_mean"]))

    # === Сводка ===
    print(f"\n{'=' * 70}")
    print(f"СВОДКА K-FOLD ({args.n_folds} folds)")
    print(f"{'=' * 70}")

    summary_rows = []
    all_model_names = sorted(all_fold_dice.keys())
    for model_name in all_model_names:
        dices = all_fold_dice[model_name]
        ious = all_fold_iou[model_name]
        if len(dices) < 2:
            continue

        mean_d = np.mean(dices)
        std_d = np.std(dices, ddof=1)
        mean_i = np.mean(ious)
        std_i = np.std(ious, ddof=1)

        t_val = stats.t.ppf(0.975, df=len(dices) - 1)
        ci_d = t_val * std_d / np.sqrt(len(dices))
        ci_i = t_val * std_i / np.sqrt(len(ious))

        print(f"  {model_name:20s} | Dice={mean_d:.4f}±{ci_d:.4f} | IoU={mean_i:.4f}±{ci_i:.4f}")
        print(f"  {'':20s} | folds: {['%.4f' % d for d in dices]}")

        summary_rows.append(
            {
                "model": model_name,
                "dice_mean": mean_d,
                "dice_std": std_d,
                "dice_ci95": ci_d,
                "iou_mean": mean_i,
                "iou_std": std_i,
                "iou_ci95": ci_i,
            }
        )

    summary_path = results_dir / "kfold_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "dice_mean", "dice_std", "dice_ci95", "iou_mean", "iou_std", "iou_ci95"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # === Попарные t-тесты ===
    print(f"\n{'=' * 70}")
    print("ПОПАРНЫЕ t-ТЕСТЫ (парный t-критерий Стьюдента)")
    print(f"{'=' * 70}")

    pvalue_rows = []
    valid_models = [m for m in all_model_names if len(all_fold_dice.get(m, [])) >= 2]

    for m1, m2 in combinations(valid_models, 2):
        d1 = all_fold_dice[m1]
        d2 = all_fold_dice[m2]
        if len(d1) != len(d2) or len(d1) < 2:
            continue

        t_stat, p_val = stats.ttest_rel(d1, d2)
        sig = "ДА" if p_val < 0.05 else "НЕТ"
        diff = np.mean(d1) - np.mean(d2)

        print(f"  {m1:20s} vs {m2:20s} | diff={diff:+.4f} | p={p_val:.4f} | значимо: {sig}")

        pvalue_rows.append(
            {
                "model_1": m1,
                "model_2": m2,
                "dice_diff": diff,
                "t_stat": t_stat,
                "p_value": p_val,
                "significant_005": sig,
            }
        )

    pval_path = results_dir / "kfold_pvalues.csv"
    with open(pval_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model_1", "model_2", "dice_diff", "t_stat", "p_value", "significant_005"]
        )
        writer.writeheader()
        writer.writerows(pvalue_rows)

    print("\nРезультаты сохранены:")
    print(f"  Детально: {csv_path}")
    print(f"  Сводка:   {summary_path}")
    print(f"  p-values: {pval_path}")


if __name__ == "__main__":
    main()
