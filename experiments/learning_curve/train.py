#!/usr/bin/env python3
"""
Единый train entrypoint для learning curve эксперимента.

Поддерживаемые модели (--models):
    unetpp
    deeplabv3plus
    segformer
    dinov3_frozen_linearhead

Идея эксперимента:
- fixed base weak train = synthetic + pseudo_real
- далее добавляется доля manual_train_pool
- val и test фиксированы learning_curve_split.json

Рекомендуемая структура:
    experiments/
    └── learning_curve/
        ├── train.py
        ├── common.py
        └── modeling.py

Примеры запуска:
    uv run python3 experiments/learning_curve/train.py --epochs 20
    uv run python3 experiments/learning_curve/train.py --models segformer unetpp --epochs 20
    uv run python3 experiments/learning_curve/train.py --models dinov3_frozen_linearhead --epochs 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import (
    RawSegDataset,
    append_or_replace_results,
    collect_manual_samples,
    load_learning_curve_split,
    load_pseudo_real_samples_from_paths,
    load_synthetic_samples,
    set_reproducibility,
    stratified_subset,
)
from modeling import (
    DEFAULT_ENCODERS,
    DINOv3SegModel,
    SUPPORTED_MODELS,
    attach_runtime_collators,
    build_model_and_runtime,
    build_optimizer,
    forward_logits,
    make_checkpoint_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learning curve experiment for weak+manual training")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"), help="Корень ручного датасета")
    parser.add_argument(
        "--split-cache",
        type=Path,
        default=Path("output/learning_curve/learning_curve_split.json"),
        help="JSON со split формата manual_train_pool/pseudo_real_train_pool/val/test",
    )
    parser.add_argument(
        "--synthetic-dir",
        type=Path,
        default=Path("dataset/synthetic"),
        help="Папка с synthetic изображениями",
    )
    parser.add_argument(
        "--synthetic-annot-dir",
        type=Path,
        default=Path("dataset/synthetic_annotated"),
        help="Папка с pseudo-labels для synthetic",
    )
    parser.add_argument(
        "--pseudo-real-annot-dir",
        type=Path,
        default=Path("dataset/real_annotated"),
        help="Папка с pseudo-labels для реальных изображений",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output/learning_curve"),
        help="Папка для csv и checkpoints learning curve",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=SUPPORTED_MODELS,
        help=f"Список моделей. Доступно: {', '.join(SUPPORTED_MODELS)}",
    )
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dice-weight", type=float, default=0.6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--encoder-weights", type=str, default="imagenet")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()



def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна, переключаемся на CPU")
        return torch.device("cpu")
    return torch.device(device_arg)



def validate_models(models: list[str]) -> list[str]:
    normalized = [model.lower() for model in models]
    invalid = [model for model in normalized if model not in SUPPORTED_MODELS]
    if invalid:
        raise ValueError(f"Неизвестные модели: {invalid}. Доступные: {SUPPORTED_MODELS}")
    return normalized



def build_criterion(dice_weight: float):
    dice_loss_fn = smp.losses.DiceLoss(mode="binary")
    bce_loss_fn = nn.BCEWithLogitsLoss()

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return dice_weight * dice_loss_fn(logits, targets) + (1.0 - dice_weight) * bce_loss_fn(logits, targets)

    return criterion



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



def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    model_name: str,
    img_size: int,
) -> float:
    model.train()
    if model_name == "dinov3_frozen_linearhead" and isinstance(model, DINOv3SegModel):
        model.backbone.eval()

    running_loss = 0.0

    for inputs, masks in tqdm(loader, desc="  train", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = forward_logits(model, inputs, model_name, img_size)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / max(1, len(loader))


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    device: torch.device,
    threshold: float,
    model_name: str,
    img_size: int,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    dice_vals: list[float] = []
    iou_vals: list[float] = []

    for inputs, masks in loader:
        inputs = inputs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = forward_logits(model, inputs, model_name, img_size)
        total_loss += criterion(logits, masks).item()

        preds = (torch.sigmoid(logits) > threshold).float()
        dice_vals.append(dice_score(preds, masks))
        iou_vals.append(iou_score(preds, masks))

    mean_loss = total_loss / max(1, len(loader))
    return mean_loss, float(np.mean(dice_vals)), float(np.mean(iou_vals))



def build_loaders(
    model: nn.Module,
    runtime_model_name: str,
    encoder: str,
    encoder_weights: str,
    train_samples,
    eval_samples,
    img_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    _, runtime, train_transform, val_transform = build_model_and_runtime(
        model_name=runtime_model_name,
        encoder=encoder,
        encoder_weights=encoder_weights,
        device=device,
        img_size=img_size,
    )
    train_collate_fn, eval_collate_fn = attach_runtime_collators(
        model=model,
        runtime=runtime,
        train_transform=train_transform,
        val_transform=val_transform,
    )

    train_loader = DataLoader(
        RawSegDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=train_collate_fn,
    )
    eval_loader = DataLoader(
        RawSegDataset(eval_samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=eval_collate_fn,
    )
    return train_loader, eval_loader



def train_or_load_run(
    model_name: str,
    encoder: str,
    args: argparse.Namespace,
    device: torch.device,
    train_samples,
    val_samples,
    checkpoint_path: Path,
):
    model, runtime, _, _ = build_model_and_runtime(
        model_name=model_name,
        encoder=encoder,
        encoder_weights=args.encoder_weights,
        device=device,
        img_size=args.img_size,
    )

    criterion = build_criterion(args.dice_weight)
    train_loader, val_loader = build_loaders(
        model=model,
        runtime_model_name=runtime.model_name,
        encoder=encoder,
        encoder_weights=args.encoder_weights,
        train_samples=train_samples,
        eval_samples=val_samples,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    if checkpoint_path.exists() and not args.force_retrain:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        best_val_dice = float(checkpoint.get("best_val_dice", 0.0))
        print(f"Checkpoint уже существует, переиспользуем: {checkpoint_path}")
        return model, runtime, criterion, best_val_dice

    optimizer = build_optimizer(
        model=model,
        model_name=model_name,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_dice = 0.0
    best_val_iou = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            model_name=model_name,
            img_size=args.img_size,
        )
        scheduler.step()

        val_loss, val_dice, val_iou = evaluate_loader(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
            model_name=model_name,
            img_size=args.img_size,
        )

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_dice={val_dice:.4f} | "
            f"val_iou={val_iou:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_val_iou = val_iou
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"Не удалось получить best_state для модели {model_name}")

    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "best_val_dice": best_val_dice,
            "best_val_iou": best_val_iou,
            "model_name": model_name,
            "encoder": encoder,
            "img_size": args.img_size,
            "threshold": args.threshold,
        },
        checkpoint_path,
    )
    print(f"  -> Чекпоинт сохранён: {checkpoint_path}")

    return model, runtime, criterion, best_val_dice



def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    models = validate_models(args.models)
    set_reproducibility(args.seed)

    print("Загрузка manual samples...")
    manual_samples = collect_manual_samples(args.dataset_dir)
    print(f"Manual samples total: {len(manual_samples)}")

    print(f"Используем split cache: {args.split_cache}")
    manual_train_pool, pseudo_real_paths, manual_val, manual_test = load_learning_curve_split(
        split_cache=args.split_cache,
        all_manual_samples=manual_samples,
    )
    print(f"Manual train pool: {len(manual_train_pool)}")
    print(f"Pseudo-real paths: {len(pseudo_real_paths)}")
    print(f"Manual val:        {len(manual_val)}")
    print(f"Manual test:       {len(manual_test)}")

    synthetic_samples = load_synthetic_samples(
        synth_dir=args.synthetic_dir,
        annot_dir=args.synthetic_annot_dir,
    )
    print(f"Synthetic samples: {len(synthetic_samples)}")

    pseudo_real_samples = load_pseudo_real_samples_from_paths(
        image_paths=pseudo_real_paths,
        annot_dir=args.pseudo_real_annot_dir,
    )
    print(f"Pseudo-real samples: {len(pseudo_real_samples)}")

    base_train_samples = synthetic_samples + pseudo_real_samples
    print(f"Base weak train total (synthetic + pseudo_real): {len(base_train_samples)}")

    stages = [("weak_base_only", 0.0)] + [("weak_base_plus_manual", frac) for frac in args.fractions]

    args.output_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_root / "learning_curve_results.csv"

    for model_name in models:
        encoder = DEFAULT_ENCODERS[model_name]
        model_output_dir = args.output_root / model_name
        checkpoints_dir = model_output_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "#" * 80)
        print(f"MODEL: {model_name} | encoder/backbone: {encoder}")
        print("#" * 80)

        for stage_name, frac in stages:
            print("\n" + "=" * 70)

            if stage_name == "weak_base_only":
                manual_subset = []
                print(f"{model_name} | STAGE: SYNTHETIC + PSEUDO_REAL ONLY")
            else:
                manual_subset = stratified_subset(
                    manual_train_pool,
                    fraction=frac,
                    seed=args.seed,
                )
                print(f"{model_name} | STAGE: SYNTHETIC + PSEUDO_REAL + {frac:.0%} MANUAL TRAIN POOL")

            train_samples = base_train_samples + manual_subset
            checkpoint_name = make_checkpoint_name(model_name, stage_name, frac)
            checkpoint_path = checkpoints_dir / checkpoint_name

            print(f"Manual subset: {len(manual_subset)}")
            print(f"Train total:   {len(train_samples)}")
            print(f"Val total:     {len(manual_val)}")
            print(f"Test total:    {len(manual_test)}")

            model, runtime, criterion, best_val_dice = train_or_load_run(
                model_name=model_name,
                encoder=encoder,
                args=args,
                device=device,
                train_samples=train_samples,
                val_samples=manual_val,
                checkpoint_path=checkpoint_path,
            )

            _, test_loader = build_loaders(
                model=model,
                runtime_model_name=runtime.model_name,
                encoder=encoder,
                encoder_weights=args.encoder_weights,
                train_samples=manual_test,
                eval_samples=manual_test,
                img_size=args.img_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
            )

            _, test_dice_mean, test_iou_mean = evaluate_loader(
                model=model,
                loader=test_loader,
                criterion=criterion,
                device=device,
                threshold=args.threshold,
                model_name=model_name,
                img_size=args.img_size,
            )

            row = {
                "model_name": model_name,
                "stage": stage_name,
                "manual_fraction": frac,
                "manual_count": len(manual_subset),
                "base_weak_count": len(base_train_samples),
                "train_total": len(train_samples),
                "val_count": len(manual_val),
                "test_count": len(manual_test),
                "best_val_dice": float(best_val_dice),
                "test_dice_mean": float(test_dice_mean),
                "test_iou_mean": float(test_iou_mean),
                "checkpoint_path": str(checkpoint_path),
            }
            append_or_replace_results(csv_path, row)
            print(f"Промежуточный CSV обновлён: {csv_path}")

            del model
            torch.cuda.empty_cache()

    print("\nВсе выбранные модели обработаны.")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
