"""
Единый baseline-скрипт визуализации.

Поддерживает 2 типа визуализации:
1) charts      — агрегированные графики по CSV-результатам evaluate.py
2) qualitative — qualitative-сетка по одному тестовому изображению
3) all         — оба режима за один запуск

Примеры запуска:
    # Только графики по CSV
    uv run python3 experiments/baseline/plot.py \
        --kind charts \
        --results-dir output/baseline/results \
        --out-dir output/baseline/charts

    # Только qualitative-сетка (по умолчанию SegFormer vs SAM3)
    uv run python3 experiments/baseline/plot.py \
        --kind qualitative \
        --dataset-dir dataset \
        --split-cache output/baseline/split.json \
        --out-dir output/baseline/charts \
        --image-idx random

    # Всё сразу
    uv run python3 experiments/baseline/plot.py --kind all

Зависимости:
    uv add plotly pandas kaleido
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from common import Sample
from evaluate import (
    DEFAULT_SAM3_CHECKPOINT,
    DEFAULT_SAM3_PROMPT,
    DEGRADATIONS,
    dice_score,
    load_checkpoint_model,
    load_image_and_mask,
    load_sam3,
    load_test_samples,
    predict_checkpoint_prob_map,
    predict_sam3_prob_map,
    resize_mask,
    set_reproducibility,
)

# ============================================================================
# Константы для charts
# ============================================================================

MODEL_DISPLAY_NAMES = {
    "segformer_nvidia_mit-b2_best": "SegFormer-B2",
    "segformer_nvidia_mit_b2_best": "SegFormer-B2",
    "segformer": "SegFormer-B2",
    "unetpp_efficientnet-b4_best": "U-Net++",
    "deeplabv3plus_resnet50_best": "DeepLabV3+",
    "sam3_text": "SAM 3 (текстовый промпт)",
    "dinov3_frozen_linearhead_best": "DINOv3",
    "dinov3_frozen_linearhead": "DINOv3",
}

MODEL_ORDER = [
    "SegFormer-B2",
    "U-Net++",
    "DeepLabV3+",
    "SAM 3 (текстовый промпт)",
    "DINOv3",
]

MODEL_COLORS = {
    "SegFormer-B2": "#607D8B",
    "U-Net++": "#78909C",
    "DeepLabV3+": "#90A4AE",
    "SAM 3 (текстовый промпт)": "#26A69A",
    "DINOv3": "#7E57C2",
}

DEGRADATION_DISPLAY_NAMES = {
    "gaussian_noise": "Гауссов шум",
    "glare": "Блики",
    "blur": "Размытие",
    "low_contrast": "Низкий контраст",
    "color_shift": "Цветовой сдвиг",
}

DEGRADATION_ORDER = ["gaussian_noise", "glare", "blur", "low_contrast", "color_shift"]

# ============================================================================
# Константы для qualitative
# ============================================================================

QUALITATIVE_CONDITIONS = {
    "Clean": None,
    "Размытие": DEGRADATIONS["blur"],
    "Низкий контраст": DEGRADATIONS["low_contrast"],
    "Гауссов шум": DEGRADATIONS["gaussian_noise"],
}

QUALITATIVE_DEFAULT_LEFT_LABEL = "SegFormer-B2"
QUALITATIVE_DEFAULT_RIGHT_LABEL = "SAM 3 (текстовый промпт)"


# ============================================================================
# Аргументы
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline-визуализация: charts и qualitative")

    parser.add_argument(
        "--kind",
        type=str,
        default="all",
        choices=["charts", "qualitative", "all"],
        help="Что строить",
    )

    parser.add_argument("--results-dir", type=Path, default=Path("output/baseline/results"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/baseline/charts"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--split-cache", type=Path, default=Path("output/baseline/split.json"))
    parser.add_argument("--seed", type=int, default=17)

    parser.add_argument(
        "--image-idx",
        type=str,
        default="random",
        help='Индекс изображения из test split или "random"',
    )

    parser.add_argument(
        "--left-model-type",
        type=str,
        default="checkpoint",
        choices=["checkpoint", "sam3"],
        help="Левая qualitative-модель",
    )
    parser.add_argument(
        "--left-checkpoint",
        type=Path,
        default=Path("output/baseline/segformer_nvidia_mit-b2_best.pt"),
        help="Checkpoint для левой модели, если left-model-type=checkpoint",
    )
    parser.add_argument(
        "--left-label",
        type=str,
        default=QUALITATIVE_DEFAULT_LEFT_LABEL,
        help="Подпись левой модели",
    )

    parser.add_argument(
        "--right-model-type",
        type=str,
        default="sam3",
        choices=["checkpoint", "sam3"],
        help="Правая qualitative-модель",
    )
    parser.add_argument(
        "--right-checkpoint",
        type=Path,
        default=None,
        help="Checkpoint для правой модели, если right-model-type=checkpoint",
    )
    parser.add_argument(
        "--right-label",
        type=str,
        default=QUALITATIVE_DEFAULT_RIGHT_LABEL,
        help="Подпись правой модели",
    )

    parser.add_argument(
        "--sam3-checkpoint",
        type=str,
        default=DEFAULT_SAM3_CHECKPOINT,
    )
    parser.add_argument(
        "--sam3-prompt",
        type=str,
        default=DEFAULT_SAM3_PROMPT,
    )

    return parser.parse_args()


# ============================================================================
# Charts: загрузка данных
# ============================================================================


def nice_model_name(model_raw: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_raw, model_raw)



def load_clean_results(results_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for csv_path in sorted(results_dir.glob("*_clean.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        row = df.iloc[0]
        rows.append(
            {
                "model": nice_model_name(str(row["model"])),
                "dice": float(row["dice"]),
                "iou": float(row["iou"]),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["model"] = pd.Categorical(out["model"], MODEL_ORDER, ordered=True)
    return out.sort_values("model").reset_index(drop=True)



def load_degradation_results(results_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for csv_path in sorted(results_dir.glob("*_degradation.csv")):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            rows.append(
                {
                    "model": nice_model_name(str(row["model"])),
                    "degradation": str(row["degradation"]),
                    "dice": float(row["dice"]),
                    "iou": float(row["iou"]),
                    "delta_iou": float(row["delta_iou"]),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["model"] = pd.Categorical(out["model"], MODEL_ORDER, ordered=True)
    return out.sort_values(["model", "degradation"]).reset_index(drop=True)



def load_tta_results(results_dir: Path, clean_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for csv_path in sorted(results_dir.glob("*_tta.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        row = df.iloc[0]
        rows.append(
            {
                "model": nice_model_name(str(row["model"])),
                "dice_tta": float(row["dice"]),
                "iou_tta": float(row["iou"]),
            }
        )

    tta_df = pd.DataFrame(rows)
    if tta_df.empty or clean_df.empty:
        return pd.DataFrame()

    merged = clean_df[["model", "dice", "iou"]].merge(tta_df, on="model")
    merged.rename(columns={"dice": "dice_clean", "iou": "iou_clean"}, inplace=True)
    merged["delta_dice"] = merged["dice_tta"] - merged["dice_clean"]
    merged["model"] = pd.Categorical(merged["model"], MODEL_ORDER, ordered=True)
    return merged.sort_values("model").reset_index(drop=True)


# ============================================================================
# Charts: построение
# ============================================================================


def plot_clean_metrics(clean_df: pd.DataFrame, out_dir: Path) -> Path:
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=clean_df["model"],
            y=clean_df["dice"],
            name="Dice",
            marker_color="#78909C",
            text=[f"{v:.3f}" for v in clean_df["dice"]],
            textposition="outside",
            textfont_size=11,
        )
    )
    fig.add_trace(
        go.Bar(
            x=clean_df["model"],
            y=clean_df["iou"],
            name="IoU",
            marker_color="#26A69A",
            text=[f"{v:.3f}" for v in clean_df["iou"]],
            textposition="outside",
            textfont_size=11,
        )
    )

    fig.update_layout(
        title="Baseline-сравнение моделей на оригинальных изображениях",
        yaxis_title="Значение метрики",
        yaxis_range=[0.0, 1.02],
        barmode="group",
        template="plotly_white",
        width=950,
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    out_path = out_dir / "baseline_clean.png"
    fig.write_image(str(out_path), scale=2)
    print(f"  -> {out_path}")
    return out_path



def plot_degradation_metrics(clean_df: pd.DataFrame, degradation_df: pd.DataFrame, out_dir: Path) -> Path:
    categories = ["Оригинал"] + [DEGRADATION_DISPLAY_NAMES[d] for d in DEGRADATION_ORDER]
    fig = go.Figure()

    for model in MODEL_ORDER:
        if model not in clean_df["model"].astype(str).tolist():
            continue

        values: list[float] = []
        values.append(float(clean_df[clean_df["model"] == model]["dice"].values[0]))
        for degradation in DEGRADATION_ORDER:
            sub = degradation_df[
                (degradation_df["model"] == model) & (degradation_df["degradation"] == degradation)
            ]
            values.append(float(sub["dice"].values[0]) if len(sub) > 0 else 0.0)

        fig.add_trace(
            go.Bar(
                x=categories,
                y=values,
                name=model,
                marker_color=MODEL_COLORS[model],
                text=[f"{v:.3f}" for v in values],
                textposition="outside",
                textfont_size=8,
            )
        )

    fig.update_layout(
        title="Dice при различных типах деградации",
        yaxis_title="Dice",
        yaxis_range=[0.0, 1.02],
        barmode="group",
        template="plotly_white",
        width=1150,
        height=580,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )

    out_path = out_dir / "baseline_degradation.png"
    fig.write_image(str(out_path), scale=2)
    print(f"  -> {out_path}")
    return out_path



def plot_delta_heatmap(degradation_df: pd.DataFrame, out_dir: Path) -> Path:
    pivot = degradation_df.pivot_table(index="model", columns="degradation", values="delta_iou")
    pivot = pivot.reindex(index=MODEL_ORDER, columns=DEGRADATION_ORDER)
    pivot["Среднее"] = pivot.mean(axis=1)

    col_labels = [DEGRADATION_DISPLAY_NAMES[d] for d in DEGRADATION_ORDER] + ["Среднее"]
    z = pivot.values
    text = [[f"{value:.3f}" if not pd.isna(value) else "" for value in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=col_labels,
            y=list(pivot.index),
            text=text,
            texttemplate="%{text}",
            textfont_size=12,
            colorscale="RdYlGn_r",
            colorbar=dict(title="ΔIoU"),
        )
    )

    fig.update_layout(
        title="Падение IoU (ΔIoU) при деградациях",
        template="plotly_white",
        width=900,
        height=420,
        yaxis=dict(autorange="reversed"),
    )

    out_path = out_dir / "baseline_delta_heatmap.png"
    fig.write_image(str(out_path), scale=2)
    print(f"  -> {out_path}")
    return out_path



def plot_tta_metrics(tta_df: pd.DataFrame, out_dir: Path) -> Path:
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=tta_df["model"],
            y=tta_df["dice_clean"],
            name="Без TTA",
            marker_color="#78909C",
            text=[f"{v:.4f}" for v in tta_df["dice_clean"]],
            textposition="outside",
            textfont_size=10,
        )
    )
    fig.add_trace(
        go.Bar(
            x=tta_df["model"],
            y=tta_df["dice_tta"],
            name="С TTA",
            marker_color="#26A69A",
            text=[f"{v:.4f}" for v in tta_df["dice_tta"]],
            textposition="outside",
            textfont_size=10,
        )
    )

    annotations = []
    for _, row in tta_df.iterrows():
        sign = "+" if row["delta_dice"] >= 0 else ""
        color = "#2E7D32" if row["delta_dice"] >= 0 else "#C62828"
        annotations.append(
            dict(
                x=row["model"],
                y=max(row["dice_clean"], row["dice_tta"]) + 0.013,
                text=f"<b>{sign}{row['delta_dice']:.4f}</b>",
                showarrow=False,
                font=dict(size=11, color=color),
            )
        )

    fig.update_layout(
        title="Влияние Test-Time Augmentation на качество сегментации",
        yaxis_title="Dice",
        yaxis_range=[0.0, 1.02],
        barmode="group",
        template="plotly_white",
        width=950,
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=annotations,
    )

    out_path = out_dir / "baseline_tta.png"
    fig.write_image(str(out_path), scale=2)
    print(f"  -> {out_path}")
    return out_path



def run_charts(results_dir: Path, out_dir: Path) -> list[Path]:
    print(f"Читаю CSV из: {results_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_results(results_dir)
    degradation_df = load_degradation_results(results_dir)
    tta_df = load_tta_results(results_dir, clean_df)

    if clean_df.empty:
        raise RuntimeError(f"В {results_dir} не найдены *_clean.csv")

    saved_paths: list[Path] = []
    print("Генерация графиков:")
    saved_paths.append(plot_clean_metrics(clean_df, out_dir))

    if not degradation_df.empty:
        saved_paths.append(plot_degradation_metrics(clean_df, degradation_df, out_dir))
        saved_paths.append(plot_delta_heatmap(degradation_df, out_dir))

    if not tta_df.empty:
        saved_paths.append(plot_tta_metrics(tta_df, out_dir))

    return saved_paths


# ============================================================================
# Qualitative: модели и предикт
# ============================================================================


class PredictorSpec:
    def __init__(self, model_type: str, predictor, model_name: str | None, img_size: int, threshold: float, label: str):
        self.model_type = model_type
        self.predictor = predictor
        self.model_name = model_name
        self.img_size = img_size
        self.threshold = threshold
        self.label = label



def load_predictor_spec(
    model_type: str,
    checkpoint: Path | None,
    label: str,
    device: torch.device,
    sam3_checkpoint: str,
) -> PredictorSpec:
    if model_type == "checkpoint":
        if checkpoint is None:
            raise ValueError("Для checkpoint-модели нужно передать checkpoint")
        predictor, model_name, img_size, threshold = load_checkpoint_model(checkpoint, device)
        return PredictorSpec(
            model_type="checkpoint",
            predictor=predictor,
            model_name=model_name,
            img_size=img_size,
            threshold=threshold,
            label=label,
        )

    predictor = load_sam3(device, sam3_checkpoint)
    return PredictorSpec(
        model_type="sam3",
        predictor=predictor,
        model_name="sam3_text",
        img_size=512,
        threshold=0.5,
        label=label,
    )



def predict_binary_mask(spec: PredictorSpec, image: np.ndarray, sam3_prompt: str, device: torch.device) -> np.ndarray:
    if spec.model_type == "checkpoint":
        probs = predict_checkpoint_prob_map(
            model=spec.predictor,
            model_name=spec.model_name or "",
            image=image,
            img_size=spec.img_size,
            device=device,
        )
    else:
        probs = predict_sam3_prob_map(
            processor=spec.predictor,
            image=image,
            img_size=spec.img_size,
            prompt=sam3_prompt,
            device=device,
        )

    pred = (probs > spec.threshold).astype(np.uint8)
    return pred


# ============================================================================
# Qualitative: построение
# ============================================================================



def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.4) -> np.ndarray:
    base = image.copy()
    overlay = base.copy()
    overlay[mask > 0.5] = np.array(color, dtype=np.uint8)
    return cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0)



def select_sample(samples: list[Sample], image_idx: str) -> tuple[int, Sample]:
    if not samples:
        raise RuntimeError("Пустой список test samples")

    if image_idx == "random":
        index = random.randint(0, len(samples) - 1)
    else:
        index = int(image_idx)
        if index < 0 or index >= len(samples):
            raise IndexError(f"image_idx={index} вне диапазона [0, {len(samples) - 1}]")

    return index, samples[index]



def build_qualitative_figure(
    image_np: np.ndarray,
    gt_mask: np.ndarray,
    degraded_images: dict[str, np.ndarray],
    left_preds: dict[str, dict],
    right_preds: dict[str, dict],
    left_label: str,
    right_label: str,
) -> go.Figure:
    condition_names = list(QUALITATIVE_CONDITIONS.keys())
    n_cols = len(condition_names)
    n_rows = 3

    titles: list[str] = []
    for condition in condition_names:
        titles.append(f"<b>{condition}</b>")
    for condition in condition_names:
        titles.append(f"<b>Dice = {left_preds[condition]['dice']:.3f}</b>")
    for condition in condition_names:
        titles.append(f"<b>Dice = {right_preds[condition]['dice']:.3f}</b>")

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        vertical_spacing=0.02,
        horizontal_spacing=0.008,
    )

    size = max(left_preds[condition_names[0]]["mask"].shape[0], right_preds[condition_names[0]]["mask"].shape[0])
    gt_resized = cv2.resize(gt_mask.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)

    for col_idx, condition in enumerate(condition_names):
        col = col_idx + 1
        degraded = degraded_images[condition]
        degraded_resized = cv2.resize(degraded, (size, size), interpolation=cv2.INTER_LINEAR)

        gt_overlay = overlay_mask(degraded_resized, gt_resized, (0, 200, 0), alpha=0.35)
        fig.add_trace(go.Image(z=gt_overlay), row=1, col=col)

        left_mask_resized = cv2.resize(
            left_preds[condition]["mask"].astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        )
        left_overlay = overlay_mask(degraded_resized, left_mask_resized, (0, 120, 255), alpha=0.4)
        fig.add_trace(go.Image(z=left_overlay), row=2, col=col)

        right_mask_resized = cv2.resize(
            right_preds[condition]["mask"].astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_NEAREST,
        )
        right_overlay = overlay_mask(degraded_resized, right_mask_resized, (233, 30, 99), alpha=0.4)
        fig.add_trace(go.Image(z=right_overlay), row=3, col=col)

    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)

    custom_annotations = list(fig.layout.annotations)
    row_labels = [
        "<b>Оригинал + GT</b>",
        f"<b>{left_label}</b>",
        f"<b>{right_label}</b>",
    ]
    row_y = [0.84, 0.50, 0.16]

    for label, y in zip(row_labels, row_y):
        custom_annotations.append(
            dict(
                x=-0.055,
                y=y,
                xref="paper",
                yref="paper",
                text=label,
                showarrow=False,
                textangle=-90,
                font=dict(size=20, color="#2a3f5f"),
                xanchor="center",
                yanchor="middle",
                align="center",
            )
        )

    fig.update_layout(
        annotations=custom_annotations,
        width=285 * n_cols,
        height=290 * n_rows,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=115, r=20, t=55, b=20),
        font=dict(size=14, color="#2a3f5f"),
    )

    return fig



def run_qualitative(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство для qualitative: {device}")

    samples = load_test_samples(
        dataset_dir=args.dataset_dir,
        split_cache=args.split_cache,
        seed=args.seed,
    )
    selected_index, sample = select_sample(samples, args.image_idx)
    print(f"Выбрано тестовое изображение #{selected_index}: {sample.image_path.name}")

    image_np, gt_mask = load_image_and_mask(sample)

    degraded_images: dict[str, np.ndarray] = {}
    for condition_name, degradation_fn in QUALITATIVE_CONDITIONS.items():
        degraded_images[condition_name] = image_np.copy() if degradation_fn is None else degradation_fn(image_np)

    left_spec = load_predictor_spec(
        model_type=args.left_model_type,
        checkpoint=args.left_checkpoint,
        label=args.left_label,
        device=device,
        sam3_checkpoint=args.sam3_checkpoint,
    )
    right_spec = load_predictor_spec(
        model_type=args.right_model_type,
        checkpoint=args.right_checkpoint,
        label=args.right_label,
        device=device,
        sam3_checkpoint=args.sam3_checkpoint,
    )

    left_preds: dict[str, dict] = {}
    right_preds: dict[str, dict] = {}

    left_size = left_spec.img_size
    right_size = right_spec.img_size
    gt_left = resize_mask(gt_mask, left_size)
    gt_right = resize_mask(gt_mask, right_size)

    print(f"Предсказания: {left_spec.label}")
    for condition_name, degraded_image in degraded_images.items():
        pred = predict_binary_mask(left_spec, degraded_image, args.sam3_prompt, device)
        pred_resized = cv2.resize(pred.astype(np.float32), (left_size, left_size), interpolation=cv2.INTER_NEAREST)
        metric = dice_score(pred_resized, gt_left)
        left_preds[condition_name] = {"mask": pred, "dice": metric}
        print(f"  {condition_name}: Dice={metric:.4f}")

    print(f"Предсказания: {right_spec.label}")
    for condition_name, degraded_image in degraded_images.items():
        pred = predict_binary_mask(right_spec, degraded_image, args.sam3_prompt, device)
        pred_resized = cv2.resize(pred.astype(np.float32), (right_size, right_size), interpolation=cv2.INTER_NEAREST)
        metric = dice_score(pred_resized, gt_right)
        right_preds[condition_name] = {"mask": pred, "dice": metric}
        print(f"  {condition_name}: Dice={metric:.4f}")

    figure = build_qualitative_figure(
        image_np=image_np,
        gt_mask=gt_mask,
        degraded_images=degraded_images,
        left_preds=left_preds,
        right_preds=right_preds,
        left_label=left_spec.label,
        right_label=right_spec.label,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "baseline_visual_comparison.png"
    figure.write_image(str(out_path), scale=2)
    print(f"  -> {out_path}")
    return out_path


# ============================================================================
# Main
# ============================================================================



def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []

    if args.kind in {"charts", "all"}:
        saved_paths.extend(run_charts(args.results_dir, args.out_dir))

    if args.kind in {"qualitative", "all"}:
        saved_paths.append(run_qualitative(args))

    print("\nГотово!")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
