#!/usr/bin/env python3
"""
LoRA fine-tuning для Stable Diffusion XL на изображениях тритонов.

Особенности:
- аккуратная структура кода;
- поддержка batch_size > 1;
- рекурсивный сбор изображений;
- корректная RGB-нормализация;
- сохранение training_config.json;
- PEFT LoRA на UNet, совместимо с generate_synthetic.py
  (через PEFT fallback, который мы уже добавили).

Пример запуска:
    uv run python3 gen_synthetic/train_lora.py \
        --data_dir dataset/dataset_raw/all_images \
        --output_dir lora_newt \
        --num_train_epochs 30 \
        --resolution 512 \
        --mixed_precision bf16 \
        --max_images 150
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

# ============================================================================
# Константы
# ============================================================================

DEFAULT_MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".JPG",
    ".JPEG",
    ".PNG",
    ".BMP",
    ".TIF",
    ".TIFF",
}

TRAIN_PROMPTS = [
    "a photo of newt_belly, ventral surface of a newt on wet cloth in a petri dish, belly up, spotted pattern, laboratory photography",
    "a photo of newt_belly, newt belly with black spots on yellow skin, wet napkin background, scientific documentation",
    "a photo of newt_belly, amphibian ventral view, spotted belly pattern, glass petri dish, lab environment",
    "a photo of newt_belly, close-up of newt underside, yellow and black spotted pattern, moist cloth, number tag visible",
    "a photo of newt_belly, triturus belly surface, dark spots on bright yellow-green skin, petri dish on cloth",
]


# ============================================================================
# Конфиг
# ============================================================================

@dataclass(frozen=True)
class TrainConfig:
    data_dir: Path
    output_dir: Path
    model_name: str
    resolution: int
    train_batch_size: int
    gradient_accumulation_steps: int
    num_train_epochs: int
    learning_rate: float
    lr_scheduler: str
    lr_warmup_steps: int
    lora_rank: int
    lora_alpha: int
    seed: int
    mixed_precision: str
    save_every_n_epochs: int
    max_images: int | None
    num_workers: int


# ============================================================================
# Аргументы
# ============================================================================

def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning SDXL на изображениях тритонов")

    parser.add_argument("--data_dir", type=Path, required=True, help="Папка с изображениями")
    parser.add_argument("--output_dir", type=Path, default=Path("lora_newt"), help="Куда сохранить LoRA")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="cosine")
    parser.add_argument("--lr_warmup_steps", type=int, default=50)
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--save_every_n_epochs", type=int, default=25)
    parser.add_argument("--max_images", type=int, default=None, help="Макс. число изображений")
    parser.add_argument("--num_workers", type=int, default=2)

    args = parser.parse_args()

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Папка с данными не найдена: {args.data_dir}")
    if args.resolution <= 0:
        raise ValueError("--resolution должен быть > 0")
    if args.train_batch_size <= 0:
        raise ValueError("--train_batch_size должен быть > 0")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("--gradient_accumulation_steps должен быть > 0")
    if args.num_train_epochs <= 0:
        raise ValueError("--num_train_epochs должен быть > 0")
    if args.save_every_n_epochs <= 0:
        raise ValueError("--save_every_n_epochs должен быть > 0")

    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        resolution=args.resolution,
        train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        lr_scheduler=args.lr_scheduler,
        lr_warmup_steps=args.lr_warmup_steps,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
        mixed_precision=args.mixed_precision,
        save_every_n_epochs=args.save_every_n_epochs,
        max_images=args.max_images,
        num_workers=args.num_workers,
    )


# ============================================================================
# Dataset
# ============================================================================

def collect_image_paths(data_dir: Path, max_images: int | None, seed: int) -> list[Path]:
    image_paths = sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise ValueError(f"Не найдено изображений в {data_dir}")

    if max_images is not None and len(image_paths) > max_images:
        rng = random.Random(seed)
        image_paths = list(image_paths)
        rng.shuffle(image_paths)
        image_paths = sorted(image_paths[:max_images])

    return image_paths


def build_image_transform(resolution: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(resolution),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),  # -> [-1, 1]
        ]
    )


class NewtLoraDataset(Dataset):
    def __init__(self, image_paths: list[Path], resolution: int):
        self.image_paths = image_paths
        self.transform = build_image_transform(resolution)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image_path = self.image_paths[idx]

        with Image.open(image_path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")

        pixel_values = self.transform(image)
        prompt = random.choice(TRAIN_PROMPTS)

        return {
            "pixel_values": pixel_values,
            "prompt": prompt,
            "image_path": str(image_path),
        }


def collate_fn(examples: list[dict[str, Any]]) -> dict[str, Any]:
    pixel_values = torch.stack([ex["pixel_values"] for ex in examples]).contiguous()
    prompts = [ex["prompt"] for ex in examples]
    image_paths = [ex["image_path"] for ex in examples]

    return {
        "pixel_values": pixel_values,
        "prompts": prompts,
        "image_paths": image_paths,
    }


# ============================================================================
# Prompt encoding
# ============================================================================

def encode_prompts(
    prompts: list[str],
    tokenizer_1: CLIPTokenizer,
    tokenizer_2: CLIPTokenizer,
    text_encoder_1: CLIPTextModel,
    text_encoder_2: CLIPTextModelWithProjection,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens_1 = tokenizer_1(
        prompts,
        padding="max_length",
        max_length=tokenizer_1.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    tokens_2 = tokenizer_2(
        prompts,
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        enc_1 = text_encoder_1(
            tokens_1.input_ids.to(device),
            attention_mask=tokens_1.attention_mask.to(device),
            output_hidden_states=True,
        )
        enc_2 = text_encoder_2(
            tokens_2.input_ids.to(device),
            attention_mask=tokens_2.attention_mask.to(device),
            output_hidden_states=True,
        )

    prompt_embeds_1 = enc_1.hidden_states[-2]
    prompt_embeds_2 = enc_2.hidden_states[-2]
    pooled_prompt_embeds = enc_2.text_embeds

    prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

    return (
        prompt_embeds.to(device=device, dtype=dtype),
        pooled_prompt_embeds.to(device=device, dtype=dtype),
    )


def build_add_time_ids(
    batch_size: int,
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    add_time_ids = torch.tensor(
        [resolution, resolution, 0, 0, resolution, resolution],
        device=device,
        dtype=dtype,
    )
    add_time_ids = add_time_ids.unsqueeze(0).repeat(batch_size, 1)
    return add_time_ids


# ============================================================================
# Загрузка моделей
# ============================================================================

def get_weight_dtype(mixed_precision: str) -> torch.dtype:
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16":
        return torch.bfloat16
    return torch.float32


def load_sdxl_components(
    model_name: str,
    weight_dtype: torch.dtype,
):
    tokenizer_1 = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer_2")

    text_encoder_1 = CLIPTextModel.from_pretrained(
        model_name,
        subfolder="text_encoder",
        torch_dtype=weight_dtype,
    )
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        model_name,
        subfolder="text_encoder_2",
        torch_dtype=weight_dtype,
    )
    vae = AutoencoderKL.from_pretrained(
        model_name,
        subfolder="vae",
        torch_dtype=weight_dtype,
    )
    unet = UNet2DConditionModel.from_pretrained(
        model_name,
        subfolder="unet",
        torch_dtype=weight_dtype,
    )
    noise_scheduler = DDPMScheduler.from_pretrained(model_name, subfolder="scheduler")

    return tokenizer_1, tokenizer_2, text_encoder_1, text_encoder_2, vae, unet, noise_scheduler


def prepare_trainable_unet(
    unet: UNet2DConditionModel,
    lora_rank: int,
    lora_alpha: int,
):
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        init_lora_weights="gaussian",
        target_modules=[
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
            "proj_in",
            "proj_out",
            "ff.net.0.proj",
            "ff.net.2",
        ],
    )

    unet = get_peft_model(unet, lora_config)
    return unet


# ============================================================================
# Сохранение
# ============================================================================

def save_training_config(config: TrainConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / "training_config.json"
    payload = asdict(config)
    payload["data_dir"] = str(config.data_dir)
    payload["output_dir"] = str(config.output_dir)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_lora_checkpoint(accelerator: Accelerator, unet, save_path: Path) -> None:
    save_path.mkdir(parents=True, exist_ok=True)
    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_unet.save_pretrained(save_path)


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    config = parse_args()
    set_seed(config.seed)

    save_training_config(config)

    project_config = ProjectConfiguration(project_dir=str(config.output_dir))
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
        project_config=project_config,
    )

    device = accelerator.device
    weight_dtype = get_weight_dtype(config.mixed_precision)

    accelerator.print(f"Загрузка модели: {config.model_name}")

    (
        tokenizer_1,
        tokenizer_2,
        text_encoder_1,
        text_encoder_2,
        vae,
        unet,
        noise_scheduler,
    ) = load_sdxl_components(config.model_name, weight_dtype)

    vae.requires_grad_(False)
    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)

    vae.to(device, dtype=torch.float32)
    text_encoder_1.to(device, dtype=weight_dtype)
    text_encoder_2.to(device, dtype=weight_dtype)

    unet = prepare_trainable_unet(
        unet=unet,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
    )
    unet.print_trainable_parameters()

    try:
        unet.enable_xformers_memory_efficient_attention()
        accelerator.print("xformers включён")
    except Exception:
        accelerator.print("xformers недоступен, используем стандартный attention")

    image_paths = collect_image_paths(
        data_dir=config.data_dir,
        max_images=config.max_images,
        seed=config.seed,
    )
    accelerator.print(f"Найдено изображений для обучения: {len(image_paths)}")

    dataset = NewtLoraDataset(
        image_paths=image_paths,
        resolution=config.resolution,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=1e-2,
    )

    num_update_steps_per_epoch = math.ceil(len(dataloader) / config.gradient_accumulation_steps)
    max_train_steps = num_update_steps_per_epoch * config.num_train_epochs

    lr_scheduler = get_scheduler(
        name=config.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=max_train_steps,
    )

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet,
        optimizer,
        dataloader,
        lr_scheduler,
    )

    accelerator.print(
        f"\nНачало обучения:\n"
        f"  epochs={config.num_train_epochs}\n"
        f"  images={len(dataset)}\n"
        f"  batch_size={config.train_batch_size}\n"
        f"  grad_accum={config.gradient_accumulation_steps}\n"
        f"  resolution={config.resolution}\n"
        f"  lr={config.learning_rate}\n"
    )

    global_step = 0

    for epoch in range(config.num_train_epochs):
        unet.train()
        epoch_loss_sum = 0.0
        epoch_loss_count = 0

        for batch in dataloader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(device=device, dtype=weight_dtype)
                prompts = batch["prompts"]

                with torch.no_grad():
                    latents = vae.encode(pixel_values.float()).latent_dist.sample()
                    latents = latents.to(dtype=weight_dtype)
                    latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]

                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=device,
                    dtype=torch.long,
                )

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                prompt_embeds, pooled_prompt_embeds = encode_prompts(
                    prompts=prompts,
                    tokenizer_1=tokenizer_1,
                    tokenizer_2=tokenizer_2,
                    text_encoder_1=text_encoder_1,
                    text_encoder_2=text_encoder_2,
                    device=device,
                    dtype=weight_dtype,
                )

                add_time_ids = build_add_time_ids(
                    batch_size=bsz,
                    resolution=config.resolution,
                    device=device,
                    dtype=weight_dtype,
                )

                added_cond_kwargs = {
                    "text_embeds": pooled_prompt_embeds,
                    "time_ids": add_time_ids,
                }

                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                ).sample

                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                epoch_loss_sum += loss.detach().item()
                epoch_loss_count += 1

            if accelerator.sync_gradients:
                global_step += 1

        avg_loss = epoch_loss_sum / max(1, epoch_loss_count)

        if epoch == 0 or (epoch + 1) % 5 == 0:
            accelerator.print(
                f"Epoch {epoch + 1}/{config.num_train_epochs} | "
                f"loss={avg_loss:.4f} | "
                f"lr={lr_scheduler.get_last_lr()[0]:.2e} | "
                f"global_step={global_step}"
            )

        if (epoch + 1) % config.save_every_n_epochs == 0:
            checkpoint_path = config.output_dir / f"checkpoint-epoch{epoch + 1}"
            save_lora_checkpoint(accelerator, unet, checkpoint_path)
            accelerator.print(f"  -> Чекпоинт сохранён: {checkpoint_path}")

    final_path = config.output_dir / "final"
    save_lora_checkpoint(accelerator, unet, final_path)

    accelerator.print(f"\nОбучение завершено. LoRA-веса сохранены в {final_path}")


if __name__ == "__main__":
    main()
