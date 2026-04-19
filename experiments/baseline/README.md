# Baseline

Фиксированный baseline-эксперимент на одном split train / val / test.

## Файлы

- `train.py` — обучение одной baseline-модели
- `evaluate.py` — оценка checkpoint-моделей и SAM3 zero-shot
- `plot.py` — графики по CSV и qualitative-визуализация
- `common.py` — общие данные, split, метрики, логгер
- `modeling.py` — модели, collators, forward, optimizer

## Поддерживаемые модели

В `train.py`:
- `unetpp`
- `deeplabv3plus`
- `segformer`
- `dinov3_frozen_linearhead`

В `evaluate.py` дополнительно:
- `sam3` как text zero-shot

## Дефолтные пути

```text
output/baseline/
├── split.json
├── logs/
├── results/
└── charts/
```

## Типовой сценарий

### 1. Обучение
```bash
uv run python3 experiments/baseline/train.py --model segformer --epochs 50
```

Чекпоинты пишутся в `output/baseline/`.

### 2. Оценка
```bash
uv run python3 experiments/baseline/evaluate.py \
  --model-type checkpoint \
  --checkpoint output/baseline/segformer_nvidia_mit-b2_best.pt \
  --mode clean
```

Для SAM3:
```bash
uv run python3 experiments/baseline/evaluate.py \
  --model-type sam3 \
  --mode clean \
  --sam3-prompt "the belly section of a newt"
```

### 3. Визуализация
```bash
uv run python3 experiments/baseline/plot.py --kind charts
uv run python3 experiments/baseline/plot.py --kind qualitative --image-idx random
uv run python3 experiments/baseline/plot.py --kind all
```

## Важные замечания

- `split.json` автоматически создаётся и переиспользуется.
- `plot.py --kind qualitative` по умолчанию сравнивает `SegFormer-B2` и `SAM3`.
- Все baseline-результаты должны лежать внутри `output/baseline/`.
