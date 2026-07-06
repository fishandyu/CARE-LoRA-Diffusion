#!/usr/bin/env python
"""Generate SD3 DreamBooth evaluation images and compute DINO / CLIP-I / CLIP-T."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, List

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from care_lora.dreambooth_utils import build_eval_prompts, load_subject_classes


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", default="stabilityai/stable-diffusion-3-medium-diffusers")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--adapter_dir", default=None, help="LoRA adapter directory. Omit when --method is base/no_lora.")
    parser.add_argument("--instance_data_dir", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--class_token", default=None)
    parser.add_argument("--unique_token", default="sks")
    parser.add_argument("--prompts_file", default="dreambooth_subjects/prompts_and_classes.txt")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", default=None, help="Evaluation method label. Use base/no_lora to evaluate the pretrained model without an adapter.")
    parser.add_argument("--generation_seed", type=int, default=42)
    parser.add_argument("--num_images_per_prompt", type=int, default=4)
    parser.add_argument("--generation_batch_size", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--torch_dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--dino_model", default="facebook/dinov2-base")
    parser.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--metrics_jsonl", default=None)
    parser.add_argument("--disable_progress_bar", action="store_true", help="Disable evaluation progress bars.")
    return parser.parse_args()


def _dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def _is_base_method(method: str | None) -> bool:
    return str(method or "").strip().lower().replace("-", "_") in {"base", "baseline", "no_lora", "none"}


def _load_images(paths: Iterable[Path]) -> List[Image.Image]:
    images = []
    for path in paths:
        try:
            images.append(Image.open(path).convert("RGB"))
        except Exception:
            continue
    return images


def _image_paths(root: str | Path) -> List[Path]:
    root = Path(root)
    suffixes = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in suffixes)


def _batched(items: List, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _progress_ncols() -> int | None:
    value = os.environ.get("TQDM_NCOLS", "").strip()
    if not value:
        return None
    try:
        return max(60, int(value))
    except (TypeError, ValueError):
        return None


def _progress_mininterval(default: float = 1.0) -> float:
    try:
        return max(0.1, float(os.environ.get("TQDM_MININTERVAL", default)))
    except (TypeError, ValueError):
        return default


def _tqdm_kwargs(*, disable: bool = False, leave: bool = True) -> dict:
    ncols = _progress_ncols()
    kwargs = {
        "disable": disable,
        "dynamic_ncols": ncols is None,
        "mininterval": _progress_mininterval(),
        "leave": leave,
        "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
    }
    if ncols is not None:
        kwargs["ncols"] = ncols
    return kwargs


@torch.no_grad()
def _dino_embeddings(images: List[Image.Image], processor, model, device: torch.device, batch_size: int = 16):
    chunks = []
    for batch in _batched(images, batch_size):
        inputs = processor(images=batch, return_tensors="pt").to(device)
        outputs = model(**inputs)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            emb = outputs.pooler_output
        else:
            emb = outputs.last_hidden_state[:, 0]
        chunks.append(F.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _clip_image_embeddings(images: List[Image.Image], processor, model, device: torch.device, batch_size: int = 16):
    chunks = []
    for batch in _batched(images, batch_size):
        inputs = processor(images=batch, return_tensors="pt").to(device)
        emb = model.get_image_features(**inputs)
        chunks.append(F.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _clip_text_embeddings(prompts: List[str], processor, model, device: torch.device, batch_size: int = 16):
    chunks = []
    for batch in _batched(prompts, batch_size):
        inputs = processor(text=batch, padding=True, truncation=True, return_tensors="pt").to(device)
        emb = model.get_text_features(**inputs)
        chunks.append(F.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(chunks, dim=0)


def _mean_ref_similarity(gen_emb: torch.Tensor, ref_emb: torch.Tensor) -> float:
    # For each generated image, average similarity to all reference images; then
    # average over generated images for that prompt.
    return float(gen_emb.matmul(ref_emb.transpose(0, 1)).mean(dim=1).mean().item())


def _append_jsonl(path: str | None, payload: dict) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    prompts_file = Path(args.prompts_file)
    if not prompts_file.is_absolute():
        prompts_file = here / prompts_file

    class_token = args.class_token
    if class_token is None:
        class_map = load_subject_classes(prompts_file)
        class_token = class_map[args.subject]

    prompts = build_eval_prompts(
        prompts_file,
        subject=args.subject,
        class_token=class_token,
        unique_token=args.unique_token,
    )
    if args.max_prompts is not None:
        prompts = prompts[: max(1, int(args.max_prompts))]

    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_base = _is_base_method(args.method)

    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        revision=args.revision,
        variant=args.variant,
        torch_dtype=_dtype(args.torch_dtype),
        cache_dir=args.cache_dir,
    )
    if not is_base:
        if not args.adapter_dir:
            raise ValueError("--adapter_dir is required unless --method is base/no_lora.")
        pipe.load_lora_weights(args.adapter_dir)
    pipe.to(device)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)

    print(
        f"[eval] method={args.method} subject={args.subject} prompts={len(prompts)} "
        f"images_per_prompt={args.num_images_per_prompt} generation_batch_size={args.generation_batch_size}",
        flush=True,
    )

    generator = torch.Generator(device=device).manual_seed(int(args.generation_seed))
    total_images_per_prompt = int(args.num_images_per_prompt)
    generation_batch_size = max(1, int(args.generation_batch_size))
    generated_by_prompt: List[List[Image.Image]] = []
    generated_paths_by_prompt: List[List[str]] = []
    total_generation_batches = sum(
        (total_images_per_prompt + generation_batch_size - 1) // generation_batch_size for _ in prompts
    )
    progress = tqdm(
        total=total_generation_batches,
        desc=f"generate {args.method}/{args.subject}",
        unit="batch",
        **_tqdm_kwargs(disable=bool(args.disable_progress_bar)),
    )
    for prompt_idx, prompt in enumerate(prompts):
        images: List[Image.Image] = []
        saved_paths = []
        for start in range(0, total_images_per_prompt, generation_batch_size):
            cur_batch_size = min(generation_batch_size, total_images_per_prompt - start)
            batch_images = pipe(
                prompt=prompt,
                num_images_per_prompt=cur_batch_size,
                num_inference_steps=int(args.num_inference_steps),
                guidance_scale=float(args.guidance_scale),
                generator=generator,
            ).images
            for local_idx, image in enumerate(batch_images):
                image_idx = start + local_idx
                path = image_dir / f"prompt_{prompt_idx:03d}_image_{image_idx:02d}.png"
                image.save(path)
                saved_paths.append(str(path))
                images.append(image)
            progress.update(1)
            progress.set_postfix(
                {"prompt": f"{prompt_idx + 1}/{len(prompts)}", "imgs": len(images)},
                refresh=False,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        generated_by_prompt.append(images)
        generated_paths_by_prompt.append(saved_paths)

    progress.close()

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ref_images = _load_images(_image_paths(args.instance_data_dir))
    if not ref_images:
        raise RuntimeError(f"No reference images found in {args.instance_data_dir}")

    print(f"[eval] computing metrics for {args.method}/{args.subject}", flush=True)

    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    dino_processor = AutoImageProcessor.from_pretrained(args.dino_model, cache_dir=args.cache_dir)
    dino_model = AutoModel.from_pretrained(args.dino_model, cache_dir=args.cache_dir).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model, cache_dir=args.cache_dir)
    clip_model = CLIPModel.from_pretrained(args.clip_model, cache_dir=args.cache_dir).to(device).eval()

    dino_ref = _dino_embeddings(ref_images, dino_processor, dino_model, device)
    clip_ref = _clip_image_embeddings(ref_images, clip_processor, clip_model, device)
    clip_text = _clip_text_embeddings(prompts, clip_processor, clip_model, device)

    per_prompt = []
    metric_iter = tqdm(
        list(enumerate(zip(prompts, generated_by_prompt))),
        desc=f"metrics {args.method}/{args.subject}",
        unit="prompt",
        **_tqdm_kwargs(disable=bool(args.disable_progress_bar)),
    )
    for prompt_idx, (prompt, images) in metric_iter:
        dino_gen = _dino_embeddings(images, dino_processor, dino_model, device)
        clip_gen = _clip_image_embeddings(images, clip_processor, clip_model, device)
        clip_t = float(clip_gen.matmul(clip_text[prompt_idx : prompt_idx + 1].transpose(0, 1)).mean().item())
        row = {
            "prompt_index": prompt_idx,
            "prompt": prompt,
            "DINO": _mean_ref_similarity(dino_gen, dino_ref),
            "CLIP-I": _mean_ref_similarity(clip_gen, clip_ref),
            "CLIP-T": clip_t,
            "images": generated_paths_by_prompt[prompt_idx],
        }
        per_prompt.append(row)

    def mean_metric(key: str) -> float:
        return float(sum(row[key] for row in per_prompt) / max(len(per_prompt), 1))

    summary = {
        "type": "eval_summary",
        "subject": args.subject,
        "class_token": class_token,
        "method": args.method,
        "adapter_dir": args.adapter_dir,
        "instance_data_dir": args.instance_data_dir,
        "generation_seed": int(args.generation_seed),
        "num_images_per_prompt": int(args.num_images_per_prompt),
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "num_prompts": len(prompts),
        "DINO": mean_metric("DINO"),
        "CLIP-I": mean_metric("CLIP-I"),
        "CLIP-T": mean_metric("CLIP-T"),
        "per_prompt": per_prompt,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _append_jsonl(args.metrics_jsonl, {k: v for k, v in summary.items() if k != "per_prompt"})
    print(json.dumps({k: v for k, v in summary.items() if k != "per_prompt"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
