"""
Графики для этапа 3 (k-fold) — Plotly, улучшенная версия.

Строит:
1. Столбчатую диаграмму Dice с доверительными интервалами CI95
2. Heatmap статистической значимости (p < 0.05 / p >= 0.05)
3. Heatmap разницы средних Dice между моделями

Запуск:
    uv run python models_stage_3/gen_stage3_kfold_charts_v2.py \
        --results-dir output_kfold/results \
        --out-dir output/charts
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ── Маппинги ──────────────────────────────────────────────────
NAME_MAP = {
    "unetpp": "U-Net++",
    "deeplabv3plus": "DeepLabV3+",
    "segformer": "SegFormer-B2",
    "dinov3": "DINOv3",
    "sam3": "SAM 3 (текстовый промпт)",
    "sam3_segformer_guided_box": "SAM 3 (геометрический промпт)",
    "sam3_guided": "SAM 3 (геометрический промпт)",
}

MODEL_ORDER = [
    "SAM 3 (геометрический промпт)",
    "SegFormer-B2",
    "SAM 3 (текстовый промпт)",
    "DeepLabV3+",
    "U-Net++",
    "DINOv3",
]

COLORS = {
    "SAM 3 (геометрический промпт)": "#2E7D32",
    "SegFormer-B2": "#607D8B",
    "SAM 3 (текстовый промпт)": "#26A69A",
    "DeepLabV3+": "#90A4AE",
    "U-Net++": "#78909C",
    "DINOv3": "#7E57C2",
}


def nice(name: str) -> str:
    return NAME_MAP.get(name, name)


# ── Загрузка ──────────────────────────────────────────────────
def load_summary(results_dir: str) -> pd.DataFrame:
    base_path = os.path.join(results_dir, "kfold_summary.csv")
    guided_path = os.path.join(results_dir, "kfold_guided_summary.csv")

    base_df = pd.read_csv(base_path)
    guided_df = pd.read_csv(guided_path)

    df = pd.concat([base_df, guided_df], ignore_index=True)
    df["model"] = df["model"].map(nice)
    df["model"] = pd.Categorical(df["model"], MODEL_ORDER, ordered=True)
    df = df.sort_values("model").reset_index(drop=True)
    return df


def load_pvalues(results_dir: str) -> pd.DataFrame:
    base_path = os.path.join(results_dir, "kfold_pvalues.csv")
    guided_path = os.path.join(results_dir, "kfold_guided_pvalues.csv")

    base_df = pd.read_csv(base_path)
    guided_df = pd.read_csv(guided_path)

    df = pd.concat([base_df, guided_df], ignore_index=True)
    df["model_1"] = df["model_1"].map(nice)
    df["model_2"] = df["model_2"].map(nice)
    return df


# ── График 1: Dice + CI95 ─────────────────────────────────────
def plot_dice_ci95(summary_df: pd.DataFrame, out_dir: str):
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=summary_df["model"],
            y=summary_df["dice_mean"],
            error_y=dict(
                type="data",
                array=summary_df["dice_ci95"],
                visible=True,
                thickness=1.8,
                width=6,
                color="#2a3f5f",
            ),
            marker_color=[COLORS[m] for m in summary_df["model"]],
            text=[f"{v:.3f}" for v in summary_df["dice_mean"]],
            textposition="outside",
            textfont_size=12,
            showlegend=False,
        )
    )

    fig.update_layout(
        title="Результаты 5-fold кросс-валидации: средний Dice и CI95",
        yaxis_title="Dice",
        yaxis_range=[0.74, 0.97],
        template="plotly_white",
        width=1050,
        height=560,
        margin=dict(l=60, r=30, t=80, b=40),
        font=dict(size=14, color="#2a3f5f"),
    )

    path = os.path.join(out_dir, "stage3_kfold_dice_ci95_v2.png")
    fig.write_image(path, scale=2)
    print(f"  -> {path}")


# ── Матрица p-values ──────────────────────────────────────────
def build_pvalue_matrix(pvals_df: pd.DataFrame) -> pd.DataFrame:
    matrix = pd.DataFrame(
        np.nan,
        index=MODEL_ORDER,
        columns=MODEL_ORDER,
        dtype=float,
    )

    for _, row in pvals_df.iterrows():
        m1 = row["model_1"]
        m2 = row["model_2"]
        p = float(row["p_value"])

        if m1 in matrix.index and m2 in matrix.columns:
            matrix.loc[m1, m2] = p
            matrix.loc[m2, m1] = p

    return matrix


# ── График 2: значимо / незначимо ─────────────────────────────
def plot_significance_heatmap(pvals_df: pd.DataFrame, out_dir: str):
    pmat = build_pvalue_matrix(pvals_df)

    # 1 = значимо, 0 = не значимо
    sig = (pmat < 0.05).astype(float)
    sig = sig.where(~pmat.isna(), np.nan)

    z = sig.values
    x = list(sig.columns)
    y = list(sig.index)

    text = []
    for i in range(len(y)):
        row = []
        for j in range(len(x)):
            if i == j:
                row.append("—")
            elif pd.isna(pmat.iloc[i, j]):
                row.append("")
            else:
                label = "значимо" if pmat.iloc[i, j] < 0.05 else "не значимо"
                row.append(f"{label}<br>p={pmat.iloc[i, j]:.3f}")
        text.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13),
            zmin=0,
            zmax=1,
            colorscale=[
                [0.0, "#CFD8DC"],  # не значимо
                [0.4999, "#CFD8DC"],
                [0.5, "#66BB6A"],  # значимо
                [1.0, "#2E7D32"],
            ],
            showscale=False,
            hovertemplate="Сравнение: %{y} vs %{x}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Попарные сравнения по Dice: статистическая значимость различий",
        template="plotly_white",
        width=980,
        height=700,
        margin=dict(l=140, r=40, t=80, b=80),
        font=dict(size=14, color="#2a3f5f"),
    )

    path = os.path.join(out_dir, "stage3_kfold_significance_heatmap.png")
    fig.write_image(path, scale=2)
    print(f"  -> {path}")


# ── График 3: разница средних Dice ────────────────────────────
def build_delta_matrix(summary_df: pd.DataFrame) -> pd.DataFrame:
    mean_map = {row["model"]: float(row["dice_mean"]) for _, row in summary_df.iterrows()}

    matrix = pd.DataFrame(
        np.nan,
        index=MODEL_ORDER,
        columns=MODEL_ORDER,
        dtype=float,
    )

    for m1 in MODEL_ORDER:
        for m2 in MODEL_ORDER:
            if m1 == m2:
                matrix.loc[m1, m2] = 0.0
            else:
                matrix.loc[m1, m2] = mean_map[m1] - mean_map[m2]

    return matrix


def plot_delta_dice_heatmap(summary_df: pd.DataFrame, out_dir: str):
    dmat = build_delta_matrix(summary_df)

    z = dmat.values
    x = list(dmat.columns)
    y = list(dmat.index)

    text = []
    for i in range(len(y)):
        row = []
        for j in range(len(x)):
            if i == j:
                row.append("—")
            else:
                row.append(f"{dmat.iloc[i, j]:+.3f}")
        text.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13),
            zmid=0.0,
            zmin=-0.12,
            zmax=0.12,
            colorscale=[
                [0.0, "#C62828"],  # строка хуже столбца
                [0.5, "#FFFFFF"],
                [1.0, "#2E7D32"],  # строка лучше столбца
            ],
            colorbar=dict(title="ΔDice"),
            hovertemplate="ΔDice (%{y} - %{x}) = %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Разница средних Dice между моделями",
        template="plotly_white",
        width=980,
        height=700,
        margin=dict(l=140, r=40, t=80, b=80),
        font=dict(size=14, color="#2a3f5f"),
    )

    path = os.path.join(out_dir, "stage3_kfold_delta_dice_heatmap.png")
    fig.write_image(path, scale=2)
    print(f"  -> {path}")


# ── Main ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="output_kfold/results")
    parser.add_argument("--out-dir", default="output/charts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Читаю CSV из: {args.results_dir}")
    print(f"Сохраняю графики в: {args.out_dir}\n")

    summary_df = load_summary(args.results_dir)
    pvals_df = load_pvalues(args.results_dir)

    print("Генерация графиков:")
    plot_dice_ci95(summary_df, args.out_dir)
    plot_significance_heatmap(pvals_df, args.out_dir)
    plot_delta_dice_heatmap(summary_df, args.out_dir)

    print("\nГотово!")


if __name__ == "__main__":
    main()
