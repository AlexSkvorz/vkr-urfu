# K-fold

Основной stage-3 блок с 5-fold кросс-валидацией.

## Что здесь считается

### 1. Основной k-fold
`eval.py`

Сравниваются:
- `unetpp`
- `deeplabv3plus`
- `segformer`
- `dinov3_frozen_linearhead`
- `sam3` text zero-shot
- `sam3_guided_box` (SAM 3 с геометрическим prompt от fold-trained SegFormer)

Результаты:
- `kfold_results.csv`
- `kfold_summary.csv`
- `kfold_pvalues.csv`

### 2. Robustness / TTA
`eval_robustness.py`

Top-3 методы:
- `segformer`
- `sam3`
- `sam3_guided`

Считаются режимы:
- `clean`
- `tta_clean`
- `degradation`
- `tta_degradation`

Результаты:
- `kfold_degtta_results.csv`
- `kfold_degtta_summary.csv`
- `kfold_degtta_pvalues.csv`

### 3. Prompt search для SAM3
`eval_sam3_prompts.py`

Вспомогательный скрипт для сравнения text prompt'ов SAM3.

### 4. Визуализации
- `plot.py` — графики для основного k-fold
- `plot_robustness.py` — графики robustness/TTA
- `visual.py` — qualitative top-3 figure

## Дефолтные пути

```text
output/kfold/
├── kfold_splits.json
├── checkpoints_degtta/
└── results/
    ├── kfold_results.csv
    ├── kfold_summary.csv
    ├── kfold_pvalues.csv
    ├── kfold_degtta_results.csv
    ├── kfold_degtta_summary.csv
    ├── kfold_degtta_pvalues.csv
    └── sam3_text_prompt_results.csv
```

## Порядок запуска

### Основной k-fold
```bash
uv run python3 experiments/kfold/eval.py
uv run python3 experiments/kfold/plot.py
```

### Только конкретная модель
```bash
uv run python3 experiments/kfold/eval.py --model segformer
uv run python3 experiments/kfold/eval.py --model dinov3_frozen_linearhead
uv run python3 experiments/kfold/eval.py --model sam3
uv run python3 experiments/kfold/eval.py --model sam3_guided_box
```

### Robustness / TTA
```bash
uv run python3 experiments/kfold/eval_robustness.py
uv run python3 experiments/kfold/plot_robustness.py
```

### Prompt search для SAM3
Один split:
```bash
uv run python3 experiments/kfold/eval_sam3_prompts.py --split output/baseline/split.json
```

K-fold split:
```bash
uv run python3 experiments/kfold/eval_sam3_prompts.py --split output/kfold/kfold_splits.json --kfold
```

### Qualitative figure
```bash
uv run python3 experiments/kfold/visual.py --image-idx random
```

## Важные замечания

- `eval.py` сохраняет `output/kfold/kfold_splits.json`.
- `eval_robustness.py` переобучает SegFormer helper по fold'ам и использует его для guided SAM3 в режимах degradation/TTA.
- `eval_sam3_prompts.py` — вспомогательная утилита.
