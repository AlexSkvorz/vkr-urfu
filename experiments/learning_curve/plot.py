#!/usr/bin/env python3
"""
plot.py — визуализация learning curve эксперимента.

Работает с unified CSV, который пишет experiments/learning_curve/train.py:
    output/learning_curve/learning_curve_results.csv

Строит:
1. Heatmap абсолютных значений Dice
2. Heatmap прироста Dice относительно режима без ручной разметки

Пример запуска:
    uv run python3 experiments/learning_curve/plot.py
    uv run python3 experiments/learning_curve/plot.py \
        --csv-path output/learning_curve/learning_curve_results.csv \
        --out-dir output/learning_curve/charts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

MODEL_ORDER = ["U-Net++", "DeepLabV3+", "SegFormer-B2", "DINOv3"]
MODEL_NAME_MAP = {
    "unetpp": "U-Net++",
    "deeplabv3plus": "DeepLabV3+",
    "segformer": "SegFormer-B2",
    "dinov3_frozen_linearhead": "DINOv3",
}

MANUAL_LABELS = {
    0: "0 ручных",
    13: "13",
    32: "32",
    64: "64",
    127: "127",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Графики learning curve эксперимента")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("output/learning_curve/learning_curve_results.csv"),
        help="Unified CSV из experiments/learning_curve/train.py",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/learning_curve/charts"),
        help="Куда сохранить картинки",
    )
    return parser.parse_args()


def load_results(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Не найден CSV: {csv_path}")

    df = pd.read_csv(csv_path).copy()
    required_cols = {"model_name", "manual_count", "test_dice_mean"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"В файле {csv_path} не хватает колонок: {missing}")

    df["model"] = df["model_name"].map(MODEL_NAME_MAP)
    unknown_models = sorted(df[df["model"].isna()]["model_name"].unique().tolist())
    if unknown_models:
        raise ValueError(f"Неизвестные model_name в CSV: {unknown_models}")

    df["manual_count"] = df["manual_count"].astype(int)
    df["test_dice_mean"] = df["test_dice_mean"].astype(float)
    df["model"] = pd.Categorical(df["model"], MODEL_ORDER, ordered=True)
    df = df.sort_values(["model", "manual_count"]).reset_index(drop=True)
    return df


def infer_manual_order(df: pd.DataFrame) -> list[int]:
    order = sorted(df["manual_count"].dropna().astype(int).unique().tolist())
    return order


def build_dice_matrix(df: pd.DataFrame, manual_order: list[int]) -> pd.DataFrame:
    pivot = df.pivot_table(
        index="model",
        columns="manual_count",
        values="test_dice_mean",
        aggfunc="mean",
    )
    pivot = pivot.reindex(index=MODEL_ORDER, columns=manual_order)
    pivot.columns = [MANUAL_LABELS.get(count, str(count)) for count in pivot.columns]
    return pivot


def build_delta_matrix(df: pd.DataFrame, manual_order: list[int]) -> pd.DataFrame:
    base_map: dict[str, float] = {}
    for model in MODEL_ORDER:
        sub = df[(df["model"] == model) & (df["manual_count"] == 0)]
        if len(sub) != 1:
            raise ValueError(f"Не удалось найти базовую точку (0 ручных) для модели {model}")
        base_map[model] = float(sub["test_dice_mean"].iloc[0])

    delta_df = df.copy()
    delta_df["delta_dice"] = delta_df.apply(
        lambda row: float(row["test_dice_mean"]) - base_map[str(row["model"])],
        axis=1,
    )

    pivot = delta_df.pivot_table(
        index="model",
        columns="manual_count",
        values="delta_dice",
        aggfunc="mean",
    )
    pivot = pivot.reindex(index=MODEL_ORDER, columns=manual_order)
    pivot.columns = [MANUAL_LABELS.get(count, str(count)) for count in pivot.columns]
    return pivot


def plot_dice_heatmap(dice_matrix: pd.DataFrame, out_dir: Path) -> Path:
    z = dice_matrix.values
    x = list(dice_matrix.columns)
    y = list(dice_matrix.index)
    text = [["" if pd.isna(v) else f"{v:.3f}" for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Blues",
            zmin=float(pd.DataFrame(z).min().min()),
            zmax=float(pd.DataFrame(z).max().max()),
            colorbar=dict(title="Dice"),
        )
    )

    fig.update_layout(
        title="Dice при увеличении объёма ручной разметки",
        xaxis_title="Количество вручную размеченных изображений",
        yaxis_title="Модель",
        template="plotly_white",
        width=900,
        height=420,
        font=dict(size=14, color="#2a3f5f"),
    )

    out_path = out_dir / "learning_curve_dice_heatmap.png"
    fig.write_image(str(out_path), scale=2)
    return out_path


def plot_delta_heatmap(delta_matrix: pd.DataFrame, out_dir: Path) -> Path:
    z = delta_matrix.values
    x = list(delta_matrix.columns)
    y = list(delta_matrix.index)
    text = [["" if pd.isna(v) else f"{v:+.3f}" for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="RdYlGn",
            zmid=0.0,
            zmin=float(pd.DataFrame(z).min().min()),
            zmax=float(pd.DataFrame(z).max().max()),
            colorbar=dict(title="ΔDice"),
        )
    )

    fig.update_layout(
        title="Прирост Dice относительно режима без ручной разметки",
        xaxis_title="Количество вручную размеченных изображений",
        yaxis_title="Модель",
        template="plotly_white",
        width=900,
        height=420,
        font=dict(size=14, color="#2a3f5f"),
    )

    out_path = out_dir / "learning_curve_delta_heatmap.png"
    fig.write_image(str(out_path), scale=2)
    return out_path


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Читаю learning curve CSV: {args.csv_path}")
    print(f"Сохраняю графики в:      {args.out_dir}\n")

    df = load_results(args.csv_path)
    manual_order = infer_manual_order(df)
    print(f"manual_count точки: {manual_order}")

    dice_matrix = build_dice_matrix(df, manual_order)
    delta_matrix = build_delta_matrix(df, manual_order)

    dice_path = plot_dice_heatmap(dice_matrix, args.out_dir)
    delta_path = plot_delta_heatmap(delta_matrix, args.out_dir)

    print("Готово.")
    print(f"  -> {dice_path}")
    print(f"  -> {delta_path}")


if __name__ == "__main__":
    main()
