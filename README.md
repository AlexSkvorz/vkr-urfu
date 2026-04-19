# Triton segmentation experiments

Репозиторий с экспериментами для ВКР по сегментации брюшной поверхности тритонов.

## Структура

```text
experiments/
├── baseline/
├── learning_curve/
└── kfold/
```

## Единая схема путей

```text
output/
├── baseline/
│   ├── split.json
│   ├── logs/
│   ├── results/
│   └── charts/
├── learning_curve/
│   ├── learning_curve_split.json
│   ├── learning_curve_results.csv
│   ├── charts/
│   └── <model>/checkpoints/
└── kfold/
    ├── kfold_splits.json
    ├── results/
    ├── charts/
    └── checkpoints_degtta/
```

## Блоки

### 1. Baseline
Фиксированный split train/val/test.

См. `experiments/baseline/README.md`.

### 2. Learning curve
Фиксированный weak base (`synthetic + pseudo_real`) и постепенное добавление доли ручной разметки.

См. `experiments/learning_curve/README.md`.

### 3. K-fold
Основной 5-fold протокол, отдельный robustness/TTA блок и вспомогательная оценка prompt'ов для SAM3.

См. `experiments/kfold/README.md`.

## Рекомендуемый порядок запуска

### Baseline
```bash
uv run python3 experiments/baseline/train.py --model segformer
uv run python3 experiments/baseline/evaluate.py --model-type checkpoint --checkpoint output/baseline/segformer_nvidia_mit-b2_best.pt --mode clean
uv run python3 experiments/baseline/plot.py --kind all
```

### Learning curve
```bash
uv run python3 experiments/learning_curve/make_split.py
uv run python3 experiments/learning_curve/train.py --epochs 20
uv run python3 experiments/learning_curve/plot.py
```

### K-fold
```bash
uv run python3 experiments/kfold/eval.py
uv run python3 experiments/kfold/plot.py
uv run python3 experiments/kfold/eval_robustness.py
uv run python3 experiments/kfold/plot_robustness.py
```

## Примечания

- Все скрипты предполагают запуск из корня репозитория.
- Для картинок Plotly нужен `kaleido`.
- Для SAM3 нужен каталог `external/sam3` и checkpoint в `weights/sam3_modelscope/facebook/sam3/sam3.pt`.
- Для DINOv3 нужен backbone в `weights/dinov3_modelscope/facebook/dinov3-vitb16-pretrain-lvd1689m`.
