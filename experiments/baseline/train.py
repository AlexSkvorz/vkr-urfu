"""
Единый train entrypoint для baseline-экспериментов.

Поддерживаемые модели (--model):
    unetpp
    deeplabv3plus
    segformer
    dinov3_frozen_linearhead

Примеры запуска:
    uv run python3 experiments/baseline/train.py --dataset-dir dataset --model unetpp --epochs 50
    uv run python3 experiments/baseline/train.py --dataset-dir dataset --model deeplabv3plus --epochs 50
    uv run python3 experiments/baseline/train.py --dataset-dir dataset --model segformer --epochs 50
    uv run python3 experiments/baseline/train.py --dataset-dir dataset --model dinov3_frozen_linearhead --epochs 50
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import CSVLogger, RawNewtDataset, collect_samples, dice_score, iou_score, load_split_or_create
from modeling import (
    DEFAULT_ENCODERS,
    SUPPORTED_MODELS,
    attach_runtime_collators,
    build_model_and_runtime,
    build_optimizer,
    forward_logits,
    make_run_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение baseline-моделей сегментации брюшной поверхности тритонов")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"), help="Корневая папка датасета")
    parser.add_argument(
        "--model",
        type=str,
        default="unetpp",
        choices=SUPPORTED_MODELS,
        help="Архитектура модели",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default=None,
        help="Энкодер / backbone; по умолчанию берётся из DEFAULT_ENCODERS",
    )
    parser.add_argument(
        "--encoder-weights",
        type=str,
        default="imagenet",
        help="Веса энкодера для SMP-моделей: imagenet или none",
    )
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dice-weight", type=float, default=0.6, help="Вес Dice Loss в комбинированной функции потерь")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/baseline"),
        help="Папка для чекпоинтов и логов",
    )
    parser.add_argument(
        "--split-cache",
        type=Path,
        default=Path("output/baseline/split.json"),
        help="JSON с сохранённым train/val/test split",
    )
    return parser.parse_args()


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False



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
def evaluate(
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

        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        dice_vals.append(dice_score(preds, masks))
        iou_vals.append(iou_score(preds, masks))

    mean_loss = total_loss / max(1, len(loader))
    return mean_loss, float(np.mean(dice_vals)), float(np.mean(iou_vals))



def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = args.model.lower()
    encoder = args.encoder or DEFAULT_ENCODERS[model_name]

    print(f"Устройство: {device}")
    print(f"Модель: {model_name} | Энкодер/backbone: {encoder}")

    print("Читаем датасет...")
    all_samples = collect_samples(args.dataset_dir)
    print(f"Всего образцов: {len(all_samples)}")

    train_samples, val_samples, test_samples = load_split_or_create(
        all_samples=all_samples,
        split_cache=args.split_cache,
        seed=args.seed,
    )
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

    model, runtime, train_transform, val_transform = build_model_and_runtime(
        model_name=model_name,
        encoder=encoder,
        encoder_weights=args.encoder_weights,
        device=device,
        img_size=args.img_size,
    )
    train_collate_fn, val_collate_fn = attach_runtime_collators(
        model=model,
        runtime=runtime,
        train_transform=train_transform,
        val_transform=val_transform,
    )

    train_loader = DataLoader(
        RawNewtDataset(train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=train_collate_fn,
    )
    val_loader = DataLoader(
        RawNewtDataset(val_samples),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=val_collate_fn,
    )

    dice_loss_fn = smp.losses.DiceLoss(mode="binary")
    bce_loss_fn = nn.BCEWithLogitsLoss()

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return args.dice_weight * dice_loss_fn(logits, targets) + (1 - args.dice_weight) * bce_loss_fn(logits, targets)

    optimizer = build_optimizer(
        model=model,
        model_name=model_name,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_name = make_run_name(model_name, encoder)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"{run_name}_best.pt"
    log_path = args.output_dir / "logs" / f"{run_name}.csv"
    logger = CSVLogger(log_path)

    print(f"Чекпоинт: {checkpoint_path}")
    print(f"Лог: {log_path}")

    best_dice = 0.0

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

        val_loss, val_dice, val_iou = evaluate(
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

        logger.log(epoch, train_loss, val_loss, val_dice, val_iou)

        if val_dice > best_dice:
            best_dice = val_dice
            checkpoint = {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "val_iou": val_iou,
                "model_name": model_name,
                "encoder": encoder,
                "img_size": args.img_size,
                "threshold": args.threshold,
            }
            if model_name == "dinov3_frozen_linearhead":
                checkpoint["backbone_path"] = encoder
            torch.save(checkpoint, checkpoint_path)
            print(f"  → Лучшая модель сохранена (Dice={best_dice:.4f})")

    print(f"\nОбучение завершено. Лучший Dice на val: {best_dice:.4f}")


if __name__ == "__main__":
    main()
