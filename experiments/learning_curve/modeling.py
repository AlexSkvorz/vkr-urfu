from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch import nn
from transformers import AutoImageProcessor, AutoModel, SegformerForSemanticSegmentation

DEFAULT_DINOV3_BACKBONE = "weights/dinov3_modelscope/facebook/dinov3-vitb16-pretrain-lvd1689m"

SUPPORTED_MODELS = [
    "unetpp",
    "deeplabv3plus",
    "segformer",
    "dinov3_frozen_linearhead",
]

DEFAULT_ENCODERS = {
    "unetpp": "efficientnet-b4",
    "deeplabv3plus": "resnet50",
    "segformer": "nvidia/mit-b2",
    "dinov3_frozen_linearhead": DEFAULT_DINOV3_BACKBONE,
}

SMP_MODELS = {
    "unetpp": smp.UnetPlusPlus,
    "deeplabv3plus": smp.DeepLabV3Plus,
}


@dataclass(frozen=True)
class ModelRuntime:
    model_name: str
    collate_fn: Callable | None = None


class StandardSegCollator:
    def __init__(self, transform: A.Compose):
        self.transform = transform

    def __call__(self, batch: list[tuple[np.ndarray, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor]:
        images: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []

        for image_np, mask_np in batch:
            aug = self.transform(image=image_np, mask=mask_np)
            image_t = aug["image"]
            mask_t = aug["mask"]
            if mask_t.ndim == 2:
                mask_t = mask_t.unsqueeze(0)
            images.append(image_t)
            masks.append(mask_t.float())

        return torch.stack(images, dim=0), torch.stack(masks, dim=0)


class DinoCollator:
    def __init__(self, processor: AutoImageProcessor, transform: A.Compose):
        self.processor = processor
        self.transform = transform

    def __call__(self, batch: list[tuple[np.ndarray, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor]:
        images_np: list[np.ndarray] = []
        masks_t: list[torch.Tensor] = []

        for image_np, mask_np in batch:
            aug = self.transform(image=image_np, mask=mask_np)
            images_np.append(aug["image"])
            masks_t.append(torch.from_numpy(aug["mask"]).float().unsqueeze(0))

        encoded = self.processor(images=images_np, return_tensors="pt")
        return encoded["pixel_values"], torch.stack(masks_t, dim=0)


class DINOv3SegHead(nn.Module):
    def __init__(self, in_channels: int):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class DINOv3SegModel(nn.Module):
    def __init__(self, backbone_path: str):
        super().__init__()
        self.backbone_path = backbone_path
        self.backbone = AutoModel.from_pretrained(backbone_path)
        self.processor = AutoImageProcessor.from_pretrained(backbone_path)

        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.seg_head = DINOv3SegHead(hidden_size)

    def get_num_prefix_tokens(self) -> int:
        num_register_tokens = getattr(self.backbone.config, "num_register_tokens", 4)
        return 1 + int(num_register_tokens)

    def forward(self, pixel_values: torch.Tensor, out_size: int) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.backbone(pixel_values=pixel_values)

        tokens = outputs.last_hidden_state
        prefix_tokens = self.get_num_prefix_tokens()
        patch_tokens = tokens[:, prefix_tokens:, :]

        batch_size, num_patches, channels = patch_tokens.shape
        grid_size = int(math.sqrt(num_patches))
        if grid_size * grid_size != num_patches:
            raise RuntimeError(f"Число patch tokens ({num_patches}) не образует квадратную сетку")

        feat_map = patch_tokens.transpose(1, 2).reshape(batch_size, channels, grid_size, grid_size)
        logits = self.seg_head(feat_map)
        logits = F.interpolate(
            logits,
            size=(out_size, out_size),
            mode="bilinear",
            align_corners=False,
        )
        return logits


NORMALIZE = A.Normalize(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    max_pixel_value=255.0,
)


def build_standard_transforms(img_size: int) -> tuple[A.Compose, A.Compose]:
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
            NORMALIZE,
            ToTensorV2(),
        ]
    )

    val_tf = A.Compose(
        [
            A.Resize(img_size, img_size),
            NORMALIZE,
            ToTensorV2(),
        ]
    )
    return train_tf, val_tf



def build_dino_transforms(img_size: int) -> tuple[A.Compose, A.Compose]:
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

    val_tf = A.Compose(
        [A.Resize(img_size, img_size)]
    )
    return train_tf, val_tf



def build_model_and_runtime(
    model_name: str,
    encoder: str,
    encoder_weights: str,
    device: torch.device,
    img_size: int,
) -> tuple[nn.Module, ModelRuntime, A.Compose, A.Compose]:
    model_name = model_name.lower()

    if model_name == "segformer":
        model = SegformerForSemanticSegmentation.from_pretrained(
            encoder,
            num_labels=1,
            ignore_mismatched_sizes=True,
        ).to(device)
        train_tf, val_tf = build_standard_transforms(img_size)
        return model, ModelRuntime(model_name=model_name), train_tf, val_tf

    if model_name == "dinov3_frozen_linearhead":
        model = DINOv3SegModel(encoder).to(device)
        train_tf, val_tf = build_dino_transforms(img_size)
        return model, ModelRuntime(model_name=model_name), train_tf, val_tf

    if model_name not in SMP_MODELS:
        raise ValueError(f"Неизвестная модель: {model_name}. Доступные: {SUPPORTED_MODELS}")

    weights = None if encoder_weights.lower() == "none" else encoder_weights
    model = SMP_MODELS[model_name](
        encoder_name=encoder,
        encoder_weights=weights,
        in_channels=3,
        classes=1,
    ).to(device)
    train_tf, val_tf = build_standard_transforms(img_size)
    return model, ModelRuntime(model_name=model_name), train_tf, val_tf



def attach_runtime_collators(
    model: nn.Module,
    runtime: ModelRuntime,
    train_transform: A.Compose,
    val_transform: A.Compose,
) -> tuple[Callable | None, Callable | None]:
    if runtime.model_name == "dinov3_frozen_linearhead":
        if not isinstance(model, DINOv3SegModel):
            raise TypeError("Для DINOv3 ожидалась модель DINOv3SegModel")
        return (
            DinoCollator(model.processor, train_transform),
            DinoCollator(model.processor, val_transform),
        )

    return StandardSegCollator(train_transform), StandardSegCollator(val_transform)



def forward_logits(
    model: nn.Module,
    inputs: torch.Tensor,
    model_name: str,
    img_size: int,
) -> torch.Tensor:
    if model_name == "segformer":
        outputs = model(pixel_values=inputs)
        logits = outputs.logits
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        return F.interpolate(
            logits,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )

    if model_name == "dinov3_frozen_linearhead":
        if not isinstance(model, DINOv3SegModel):
            raise TypeError("Для DINOv3 ожидалась модель DINOv3SegModel")
        return model(inputs, out_size=img_size)

    logits = model(inputs)
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    return logits



def build_optimizer(
    model: nn.Module,
    model_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    effective_lr = lr

    if model_name == "dinov3_frozen_linearhead":
        if not isinstance(model, DINOv3SegModel):
            raise TypeError("Для DINOv3 ожидалась модель DINOv3SegModel")
        params = model.seg_head.parameters()
        effective_lr = 1e-3
    else:
        params = model.parameters()

    return torch.optim.AdamW(params, lr=effective_lr, weight_decay=weight_decay)



def make_checkpoint_name(model_name: str, stage: str, manual_fraction: float) -> str:
    if stage == "weak_base_only":
        suffix = "weak_base_only"
    else:
        suffix = f"weak_base_plus_manual_{str(manual_fraction).replace('.', 'p')}"
    return f"{model_name}_{suffix}.pt"
