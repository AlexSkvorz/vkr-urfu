"""
Генерация синтетических изображений тритонов через SDXL + LoRA.

Особенности:
- аккуратная структура кода;
- воспроизводимые seed'ы на уровне каждого изображения;
- логирование prompt'ов в JSONL;
- попытка загрузить LoRA сначала штатно через diffusers,
  при неудаче — fallback через PEFT;
- lora_scale применяется, если LoRA загружена штатным способом.

Пример запуска:
    uv run python3 gen_synthetic/generate_synthetic.py \
        --lora_dir lora_newt/final \
        --output_dir dataset/synthetic \
        --num_images 1000 \
        --batch_size 2

Оценка:
- GPU: ~8–10 ГБ VRAM при resolution=512, batch_size=2
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

# PEFT нужен только как fallback, поэтому импортируем безопасно
try:
    from peft import PeftModel
except Exception:
    PeftModel = None  # type: ignore[assignment]


# ============================================================================
# Константы
# ============================================================================

DEFAULT_MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"

PROMPT_TEMPLATES = [
    # Ребристый тритон
    "a photo of newt_belly, ventral view of a ribbed newt belly, bright yellow skin with large black spots, lying on {background}, {lighting}, sharp focus, scientific photography",
    "a photo of newt_belly, underside of Pleurodeles waltl newt, vivid yellow-orange belly with dark irregular spots, {background}, {lighting}, macro lens",
    "a photo of newt_belly, ribbed newt ventral surface, golden-yellow skin dotted with black patches, in a {container}, {lighting}",
    # Тритон Карелина
    "a photo of newt_belly, ventral view of Triturus karelinii, olive-green belly with fine dark speckles, {background}, {lighting}, detailed texture",
    "a photo of newt_belly, Karelin's newt underside, greenish-yellow skin with small dark spots, {background}, {lighting}, close-up",
    "a photo of newt_belly, southern crested newt belly surface, muted yellow-green with dense dark spotting, in a {container}, {lighting}",
    # Общие
    "a photo of newt_belly, amphibian belly pattern, {color_desc} skin with spotted pattern, {background}, {lighting}, top-down view",
    "a photo of newt_belly, newt ventral identification photo, {color_desc} belly with dark markings, {background}, {lighting}",
]

BACKGROUNDS = [
    "wet white cloth",
    "damp paper towel",
    "moist napkin",
    "wet gauze",
    "light gray fabric",
    "beige wet tissue",
    "pale yellow sponge",
    "white filter paper",
    "cream-colored cloth",
    "light blue wet paper",
]

CONTAINERS = [
    "glass petri dish",
    "clear plastic container",
    "round glass dish",
    "transparent petri plate",
    "small glass bowl",
]

LIGHTINGS = [
    "natural daylight",
    "soft fluorescent lighting",
    "bright lab illumination",
    "warm indoor light",
    "diffuse overhead lighting",
    "even ambient light",
    "slightly overexposed",
    "soft shadows",
    "neutral white balance",
]

COLOR_DESCS = [
    "bright yellow",
    "vivid golden-yellow",
    "pale yellow-green",
    "olive-green",
    "greenish-yellow",
    "warm orange-yellow",
    "light yellow with gray tones",
]

NEGATIVE_PROMPT = (
    "drawing, painting, cartoon, illustration, 3d render, cgi, text, watermark, "
    "blurry, out of focus, low quality, deformed, extra limbs, missing limbs, "
    "human, person, face, multiple animals, dorsal view, back of newt"
)


# ============================================================================
# Структуры данных
# ============================================================================


@dataclass(frozen=True)
class GenerationConfig:
    lora_dir: Path
    model_name: str
    output_dir: Path
    num_images: int
    batch_size: int
    resolution: int
    num_inference_steps: int
    guidance_scale: float
    lora_scale: float
    seed: int


@dataclass(frozen=True)
class PromptRecord:
    index: int
    filename: str
    seed: int
    prompt: str
    negative_prompt: str


# ============================================================================
# Аргументы
# ============================================================================


def parse_args() -> GenerationConfig:
    parser = argparse.ArgumentParser(description="Генерация синтетических изображений тритонов")

    parser.add_argument("--lora_dir", type=Path, required=True, help="Путь к LoRA-весам")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output_dir", type=Path, default=Path("dataset/synthetic"))
    parser.add_argument("--num_images", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--lora_scale", type=float, default=0.8, help="Сила LoRA при инференсе")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.num_images <= 0:
        raise ValueError("--num_images должен быть > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch_size должен быть > 0")
    if args.resolution <= 0:
        raise ValueError("--resolution должен быть > 0")
    if not args.lora_dir.exists():
        raise FileNotFoundError(f"LoRA директория не найдена: {args.lora_dir}")

    return GenerationConfig(
        lora_dir=args.lora_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_images=args.num_images,
        batch_size=args.batch_size,
        resolution=args.resolution,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        lora_scale=args.lora_scale,
        seed=args.seed,
    )


# ============================================================================
# Prompt builder
# ============================================================================


def build_prompt(rng: random.Random) -> str:
    template = rng.choice(PROMPT_TEMPLATES)
    return template.format(
        background=rng.choice(BACKGROUNDS),
        container=rng.choice(CONTAINERS),
        lighting=rng.choice(LIGHTINGS),
        color_desc=rng.choice(COLOR_DESCS),
    )


# ============================================================================
# Pipeline / LoRA
# ============================================================================


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def build_pipeline(config: GenerationConfig) -> tuple[StableDiffusionXLPipeline, bool]:
    device, dtype = get_device_and_dtype()

    print(f"Загрузка пайплайна: {config.model_name}")
    pipe_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "use_safetensors": True,
    }
    if dtype == torch.float16:
        pipe_kwargs["variant"] = "fp16"

    pipe = StableDiffusionXLPipeline.from_pretrained(
        config.model_name,
        **pipe_kwargs,
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    pipe = pipe.to(device)

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("xformers включён")
    except Exception:
        print("xformers не включён")

    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass

    try:
        pipe.enable_vae_tiling()
    except Exception:
        pass

    native_lora_loaded = load_lora(pipe, config.lora_dir)
    return pipe, native_lora_loaded


def load_lora(pipe: StableDiffusionXLPipeline, lora_dir: Path) -> bool:
    """
    Пытается загрузить LoRA штатным способом diffusers.
    Если не получилось — fallback через PEFT.
    Возвращает:
        True  -> LoRA загружена штатно, можно применять cross_attention_kwargs scale
        False -> fallback/нештатная загрузка, scale может не применяться
    """
    print(f"Загрузка LoRA из: {lora_dir}")

    # Предпочтительный способ
    try:
        pipe.load_lora_weights(str(lora_dir))
        print("LoRA загружена через diffusers.load_lora_weights()")
        return True
    except Exception as e:
        print(f"Не удалось загрузить LoRA штатно через diffusers: {e}")

    # Fallback через PEFT
    if PeftModel is None:
        raise RuntimeError(
            "Не удалось загрузить LoRA через diffusers, а PEFT недоступен. "
            "Установи peft или проверь формат сохранённых весов."
        )

    try:
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(lora_dir))
        if hasattr(pipe.unet, "set_adapter"):
            pipe.unet.set_adapter("default")
        print("LoRA загружена через PEFT fallback")
        return False
    except Exception as e:
        raise RuntimeError(f"Не удалось загрузить LoRA ни через diffusers, ни через PEFT: {e}") from e


# ============================================================================
# Генерация
# ============================================================================


def make_generators(
    device: str,
    start_index: int,
    batch_size: int,
    base_seed: int,
) -> tuple[list[torch.Generator], list[int]]:
    seeds: list[int] = []
    generators: list[torch.Generator] = []

    for offset in range(batch_size):
        seed = base_seed + start_index + offset
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        seeds.append(seed)
        generators.append(gen)

    return generators, seeds


def generate_batch(
    pipe: StableDiffusionXLPipeline,
    prompts: list[str],
    negative_prompts: list[str],
    generators: list[torch.Generator],
    config: GenerationConfig,
    native_lora_loaded: bool,
) -> list:
    pipe_kwargs: dict[str, Any] = {
        "prompt": prompts,
        "negative_prompt": negative_prompts,
        "num_inference_steps": config.num_inference_steps,
        "guidance_scale": config.guidance_scale,
        "width": config.resolution,
        "height": config.resolution,
        "generator": generators,
    }

    if native_lora_loaded:
        pipe_kwargs["cross_attention_kwargs"] = {"scale": config.lora_scale}

    result = pipe(**pipe_kwargs)
    return result.images


# ============================================================================
# Сохранение
# ============================================================================


def save_image(image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def append_prompt_records(records_path: Path, records: list[PromptRecord]) -> None:
    with records_path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    {
                        "index": record.index,
                        "filename": record.filename,
                        "seed": record.seed,
                        "prompt": record.prompt,
                        "negative_prompt": record.negative_prompt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    device, dtype = get_device_and_dtype()
    print(f"Устройство: {device}")
    print(f"dtype: {dtype}")
    print(f"Выходная директория: {config.output_dir}")

    pipe, native_lora_loaded = build_pipeline(config)

    if not native_lora_loaded:
        print("Внимание: LoRA загружена нештатным способом. --lora_scale может не применяться так, как ожидается.")

    records_path = config.output_dir / "prompts.jsonl"
    if records_path.exists():
        records_path.unlink()

    rng = random.Random(config.seed)

    total_batches = (config.num_images + config.batch_size - 1) // config.batch_size
    generated = 0

    print(
        f"\nСтарт генерации:\n"
        f"  num_images={config.num_images}\n"
        f"  batch_size={config.batch_size}\n"
        f"  resolution={config.resolution}\n"
        f"  steps={config.num_inference_steps}\n"
        f"  guidance_scale={config.guidance_scale}\n"
        f"  lora_scale={config.lora_scale}\n"
    )

    for batch_idx in range(total_batches):
        current_batch_size = min(config.batch_size, config.num_images - generated)

        prompts = [build_prompt(rng) for _ in range(current_batch_size)]
        negative_prompts = [NEGATIVE_PROMPT] * current_batch_size

        generators, seeds = make_generators(
            device=device,
            start_index=generated,
            batch_size=current_batch_size,
            base_seed=config.seed,
        )

        images = generate_batch(
            pipe=pipe,
            prompts=prompts,
            negative_prompts=negative_prompts,
            generators=generators,
            config=config,
            native_lora_loaded=native_lora_loaded,
        )

        batch_records: list[PromptRecord] = []

        for i, image in enumerate(images):
            global_index = generated + i
            filename = f"synthetic_{global_index:04d}.png"
            output_path = config.output_dir / filename

            save_image(image, output_path)

            batch_records.append(
                PromptRecord(
                    index=global_index,
                    filename=filename,
                    seed=seeds[i],
                    prompt=prompts[i],
                    negative_prompt=NEGATIVE_PROMPT,
                )
            )

        append_prompt_records(records_path, batch_records)

        generated += current_batch_size

        if batch_idx == 0 or (batch_idx + 1) % 10 == 0 or generated == config.num_images:
            print(f"[{generated}/{config.num_images}] сгенерировано")

    print(f"\nГотово: {generated} изображений сохранено в {config.output_dir}")
    print(f"Промпты сохранены в {records_path}")


if __name__ == "__main__":
    main()
