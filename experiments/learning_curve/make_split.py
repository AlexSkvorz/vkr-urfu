#!/usr/bin/env python3
"""
Подготовка split для learning curve эксперимента.

Берёт исходный stage-2 split формата:
    - train
    - val
    - test
    - train_sources

И создаёт отдельный learning_curve split формата:
    - manual_train_pool
    - pseudo_real_train_pool
    - val
    - test
    - meta

Идея:
- val и test фиксируются как есть;
- из train выделяются только manual и pseudo_real;
- synthetic НЕ хранится в split, он всегда добирается из dataset/synthetic + dataset/synthetic_annotated.

Примеры запуска:
    uv run python3 experiments/learning_curve/make_split.py
    uv run python3 experiments/learning_curve/make_split.py \
        --input-split "output_stage_2 (old)/split.json" \
        --output-split output/learning_curve/learning_curve_split.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Подготовка split для learning curve")
    parser.add_argument(
        "--input-split",
        type=Path,
        default=Path("output_stage_2 (old)/split.json"),
        help="Исходный stage-2 split.json с полями train/val/test/train_sources",
    )
    parser.add_argument(
        "--output-split",
        type=Path,
        default=Path("output/learning_curve/learning_curve_split.json"),
        help="Куда сохранить learning curve split",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Падать с ошибкой, если train_sources отсутствует или пуст",
    )
    return parser.parse_args()


def ensure_list(name: str, value) -> list:
    if not isinstance(value, list):
        raise ValueError(f"Поле '{name}' должно быть списком")
    return value


def ensure_dict(name: str, value) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Поле '{name}' должно быть объектом")
    return value


def main() -> None:
    args = parse_args()

    if not args.input_split.exists():
        raise FileNotFoundError(f"Не найден input split: {args.input_split}")

    with args.input_split.open(encoding="utf-8") as f:
        src = json.load(f)

    train = ensure_list("train", src.get("train"))
    val = ensure_list("val", src.get("val"))
    test = ensure_list("test", src.get("test"))

    train_sources = src.get("train_sources", {})
    if train_sources is None:
        train_sources = {}
    train_sources = ensure_dict("train_sources", train_sources)

    if args.strict and not train_sources:
        raise ValueError("В исходном split отсутствует train_sources, а включен --strict")

    manual_train_pool: list[str] = []
    pseudo_real_train_pool: list[str] = []
    skipped_no_source: list[str] = []
    skipped_other_sources: list[tuple[str, str]] = []

    for path in train:
        source = train_sources.get(path)
        if source == "manual":
            manual_train_pool.append(path)
        elif source == "pseudo_real":
            pseudo_real_train_pool.append(path)
        elif source is None:
            skipped_no_source.append(path)
        else:
            skipped_other_sources.append((path, str(source)))

    source_counter = Counter(train_sources.get(path, "missing") for path in train)

    manual_set = set(manual_train_pool)
    pseudo_real_set = set(pseudo_real_train_pool)
    val_set = set(val)
    test_set = set(test)

    overlaps = {
        "manual_train_pool ∩ val": manual_set & val_set,
        "manual_train_pool ∩ test": manual_set & test_set,
        "pseudo_real_train_pool ∩ val": pseudo_real_set & val_set,
        "pseudo_real_train_pool ∩ test": pseudo_real_set & test_set,
        "val ∩ test": val_set & test_set,
    }
    for name, overlap in overlaps.items():
        if overlap:
            raise ValueError(f"Обнаружено пересечение {name}: {len(overlap)}")

    out = {
        "manual_train_pool": manual_train_pool,
        "pseudo_real_train_pool": pseudo_real_train_pool,
        "val": val,
        "test": test,
        "meta": {
            "source_split": str(args.input_split),
            "manual_train_pool_count": len(manual_train_pool),
            "pseudo_real_train_pool_count": len(pseudo_real_train_pool),
            "val_count": len(val),
            "test_count": len(test),
            "original_train_count": len(train),
            "original_train_source_counts": dict(source_counter),
            "skipped_train_without_source_count": len(skipped_no_source),
            "skipped_other_sources_count": len(skipped_other_sources),
        },
    }

    args.output_split.parent.mkdir(parents=True, exist_ok=True)
    with args.output_split.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("Готово.")
    print(f"Input : {args.input_split}")
    print(f"Output: {args.output_split}")
    print()
    print(f"manual_train_pool:      {len(manual_train_pool)}")
    print(f"pseudo_real_train_pool: {len(pseudo_real_train_pool)}")
    print(f"val:                    {len(val)}")
    print(f"test:                   {len(test)}")
    print()
    print("train source counts:")
    for source_name, count in sorted(source_counter.items()):
        print(f"  {source_name}: {count}")

    if skipped_no_source:
        print(f"\nПропущено train-path без train_sources: {len(skipped_no_source)}")
    if skipped_other_sources:
        print(f"Пропущено train-path с другими source: {len(skipped_other_sources)}")


if __name__ == "__main__":
    main()
