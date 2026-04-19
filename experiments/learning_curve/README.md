# Learning curve

Эксперимент влияния объёма ручной разметки.

## Идея

Фиксируется weak base:
- synthetic
- pseudo_real

Далее добавляется доля `manual_train_pool`:
- `0%` (`weak_base_only`)
- `10%`
- `25%`
- `50%`
- `100%`

Val и test фиксированы отдельным split-файлом.

## Файлы

- `make_split.py` — готовит специальный split для learning curve
- `train.py` — единый entrypoint для всех моделей
- `plot.py` — heatmap по unified CSV
- `common.py` — загрузка manual / synthetic / pseudo_real и CSV helpers
- `modeling.py` — модели, transforms, collators

## Поддерживаемые модели

- `unetpp`
- `deeplabv3plus`
- `segformer`
- `dinov3_frozen_linearhead`

## Дефолтные пути

```text
output/learning_curve/
├── learning_curve_split.json
├── learning_curve_results.csv
├── charts/
├── unetpp/checkpoints/
├── deeplabv3plus/checkpoints/
├── segformer/checkpoints/
└── dinov3_frozen_linearhead/checkpoints/
```

## Порядок запуска

### 1. Подготовка split
```bash
uv run python3 experiments/learning_curve/make_split.py
```

### 2. Обучение
```bash
uv run python3 experiments/learning_curve/train.py --epochs 20
```

Только для части моделей:
```bash
uv run python3 experiments/learning_curve/train.py --models segformer unetpp --epochs 20
```

### 3. Графики
```bash
uv run python3 experiments/learning_curve/plot.py
```

## Важные замечания

- Synthetic не хранится в split: он всегда добирается из `dataset/synthetic` и `dataset/synthetic_annotated`.
- `pseudo_real_train_pool` хранится в split как список путей к исходным изображениям, а маски берутся из `dataset/real_annotated/masks`.
- Все результаты learning curve пишутся в один CSV: `output/learning_curve/learning_curve_results.csv`.
