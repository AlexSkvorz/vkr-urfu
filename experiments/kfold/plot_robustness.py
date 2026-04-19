"""
Графики для robustness / TTA (этап 3.5) — Plotly.
Версия ПОД КОНКРЕТНЫЕ CSV:
- kfold_degtta_summary.csv
- kfold_degtta_results.csv
- kfold_degtta_pvalues.csv

Строит:
1. Сгруппированные столбцы Dice без TTA для top-3 моделей
2. Heatmap абсолютного Dice по всем режимам
3. Heatmap изменения Dice при использовании TTA

Запуск:
    uv run python models_stage_3/gen_stage3_robustness_tta_charts.py \
        --results-dir output_kfold/results \
        --out-dir output/charts
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go

MODEL_NAME_MAP = {
    "segformer": "SegFormer-B2",
    "sam3": "SAM 3 (текстовый промпт)",
    "sam3_guided": "SAM 3 (геометрический промпт)",
}

MODEL_ORDER = [
    "SAM 3 (геометрический промпт)",
    "SegFormer-B2",
    "SAM 3 (текстовый промпт)",
]

MODEL_COLORS = {
    "SAM 3 (геометрический промпт)": "#2E7D32",
    "SegFormer-B2": "#607D8B",
    "SAM 3 (текстовый промпт)": "#26A69A",
}

DEGRADATION_MAP = {
    "none": "Оригинал",
    "gaussian_noise": "Гауссов шум",
    "glare": "Блики",
    "blur": "Размытие",
    "low_contrast": "Низкий контраст",
    "color_shift": "Цветовой сдвиг",
}

BASE_CONDITION_ORDER = [
    "Оригинал",
    "Гауссов шум",
    "Блики",
    "Размытие",
    "Низкий контраст",
    "Цветовой сдвиг",
]

ALL_REGIME_ORDER = BASE_CONDITION_ORDER + [f"TTA: {name}" for name in BASE_CONDITION_ORDER]


def normalize_model_name(raw: str) -> str:
    return MODEL_NAME_MAP.get(str(raw).strip().lower(), raw)


def normalize_degradation_name(raw: str) -> str:
    return DEGRADATION_MAP.get(str(raw).strip().lower(), raw)


def load_summary_csv(results_dir: str) -> pd.DataFrame:
    path = os.path.join(results_dir, "kfold_degtta_summary.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл: {path}")

    df = pd.read_csv(path).copy()

    df["model"] = df["model"].map(normalize_model_name)
    df = df[df["model"].isin(MODEL_ORDER)].copy()

    df["base_condition"] = df["degradation_name"].map(normalize_degradation_name)

    def make_regime(row) -> str:
        if row["eval_mode"] in {"clean", "degradation"}:
            return row["base_condition"]
        if row["eval_mode"] in {"tta_clean", "tta_degradation"}:
            return f"TTA: {row['base_condition']}"
        raise ValueError(f"Неизвестный eval_mode: {row['eval_mode']}")

    df["regime"] = df.apply(make_regime, axis=1)
    df["is_tta"] = df["eval_mode"].isin({"tta_clean", "tta_degradation"})

    df["model"] = pd.Categorical(df["model"], MODEL_ORDER, ordered=True)
    return df.sort_values(["model", "is_tta", "base_condition"]).reset_index(drop=True)


def plot_no_tta_bars(df: pd.DataFrame, out_dir: str):
    sub = df[df["is_tta"] == False].copy()  # noqa: E712

    pivot = sub.pivot_table(
        index="model",
        columns="base_condition",
        values="dice_mean",
    )
    pivot = pivot.reindex(index=MODEL_ORDER, columns=BASE_CONDITION_ORDER)

    fig = go.Figure()

    for model in MODEL_ORDER:
        vals = pivot.loc[model].values.astype(float)
        fig.add_trace(
            go.Bar(
                x=BASE_CONDITION_ORDER,
                y=vals,
                name=model,
                marker_color=MODEL_COLORS[model],
                text=[f"{v:.3f}" if not np.isnan(v) else "" for v in vals],
                textposition="outside",
                textfont_size=10,
            )
        )

    y_min = float(np.nanmin(pivot.values))
    y_max = float(np.nanmax(pivot.values))

    fig.update_layout(
        title="Устойчивость top-3 моделей к деградациям (без TTA)",
        yaxis_title="Dice",
        yaxis_range=[max(0.0, y_min - 0.03), min(1.0, y_max + 0.04)],
        barmode="group",
        template="plotly_white",
        width=1250,
        height=560,
        margin=dict(l=60, r=30, t=80, b=40),
        font=dict(size=14, color="#2a3f5f"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
        ),
    )

    path = os.path.join(out_dir, "stage3_top3_degradation_no_tta.png")
    fig.write_image(path, scale=2)
    print(f"  -> {path}")


def plot_absolute_heatmap(df: pd.DataFrame, out_dir: str):
    pivot = df.pivot_table(
        index="model",
        columns="regime",
        values="dice_mean",
    )
    pivot = pivot.reindex(index=MODEL_ORDER, columns=ALL_REGIME_ORDER)

    z = pivot.values
    x = list(pivot.columns)
    y = list(pivot.index)
    text = [[f"{v:.3f}" if not np.isnan(v) else "" for v in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13),
            colorscale=[
                [0.0, "#EAF4EA"],
                [0.2, "#D4E8D4"],
                [0.4, "#AED6AE"],
                [0.6, "#7FBE7F"],
                [0.8, "#4FA34F"],
                [1.0, "#1F7A1F"],
            ],
            zmin=max(0.0, float(np.nanmin(z)) - 0.02),
            zmax=min(1.0, float(np.nanmax(z)) + 0.02),
            colorbar=dict(title="Dice"),
            hovertemplate="Модель: %{y}<br>Режим: %{x}<br>Dice=%{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Качество сегментации top-3 моделей по всем режимам",
        template="plotly_white",
        width=1500,
        height=460,
        margin=dict(l=120, r=40, t=80, b=110),
        font=dict(size=14, color="#2a3f5f"),
    )

    path = os.path.join(out_dir, "stage3_top3_all_regimes_heatmap.png")
    fig.write_image(path, scale=2)
    print(f"  -> {path}")


def plot_tta_delta_heatmap(df: pd.DataFrame, out_dir: str):
    no_tta = (
        df[df["is_tta"] == False]  # noqa: E712
        .pivot_table(index="model", columns="base_condition", values="dice_mean")
        .reindex(index=MODEL_ORDER, columns=BASE_CONDITION_ORDER)
    )

    with_tta = (
        df[df["is_tta"] == True]  # noqa: E712
        .pivot_table(index="model", columns="base_condition", values="dice_mean")
        .reindex(index=MODEL_ORDER, columns=BASE_CONDITION_ORDER)
    )

    delta = with_tta - no_tta

    z = delta.values
    x = list(delta.columns)
    y = list(delta.index)
    text = [[f"{v:+.3f}" if not np.isnan(v) else "" for v in row] for row in z]

    abs_max = float(np.nanmax(np.abs(z)))
    abs_max = max(abs_max, 0.01)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13),
            zmid=0.0,
            zmin=-abs_max,
            zmax=abs_max,
            colorscale=[
                [0.0, "#C62828"],
                [0.5, "#FFFFFF"],
                [1.0, "#2E7D32"],
            ],
            colorbar=dict(title="ΔDice"),
            hovertemplate="Модель: %{y}<br>Режим: %{x}<br>ΔDice=%{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Изменение Dice при использовании TTA",
        template="plotly_white",
        width=980,
        height=460,
        margin=dict(l=120, r=40, t=80, b=70),
        font=dict(size=14, color="#2a3f5f"),
    )

    path = os.path.join(out_dir, "stage3_top3_tta_delta_heatmap.png")
    fig.write_image(path, scale=2)
    print(f"  -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="output_kfold/results")
    parser.add_argument("--out-dir", default="output/charts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Читаю CSV из: {args.results_dir}")
    print(f"Сохраняю графики в: {args.out_dir}\n")

    df = load_summary_csv(args.results_dir)

    print("Генерация графиков:")
    plot_no_tta_bars(df, args.out_dir)
    plot_absolute_heatmap(df, args.out_dir)
    plot_tta_delta_heatmap(df, args.out_dir)

    print("\nГотово!")


if __name__ == "__main__":
    main()
