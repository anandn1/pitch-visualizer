"""
image_generator.py — Generate images from visual prompts.

Backends:
  - local (default): stabilityai/sdxl-turbo via diffusers
    num_inference_steps=4, guidance_scale=0.0, fp16
  - api (fallback): HuggingFace Inference API
"""

import os
import time
import logging
import requests
from PIL import Image

from app.config import (
    IMAGE_GEN_MODE,
    IMAGE_MODEL,
    IMAGE_INFERENCE_STEPS,
    IMAGE_GUIDANCE_SCALE,
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    HF_API_TOKEN,
    OUTPUT_DIR,
)

logger = logging.getLogger(__name__)

# Shared negative prompt — prevents the most common failures in storyboard generation
NEGATIVE_PROMPT = (
    "text, words, letters, numbers, charts, graphs, tables, watermark, signature, "
    "blurry, low quality, deformed, disfigured, extra limbs, bad anatomy, "
    "cropped, out of frame, oversaturated, ugly"
)

# ---------------------------------------------------------------------------
# Local backend — SDXL-Turbo
# ---------------------------------------------------------------------------

_pipe = None


def _get_pipeline():
    """Lazy-load SDXL-Turbo pipeline. Singleton to avoid re-loading on each request."""
    global _pipe
    if _pipe is None:
        import torch
        from diffusers import AutoPipelineForText2Image

        logger.info(f"Loading {IMAGE_MODEL} pipeline (first call may take ~30s)...")
        _pipe = AutoPipelineForText2Image.from_pretrained(
            IMAGE_MODEL,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        _pipe.enable_model_cpu_offload()    # offload components to CPU to avoid OOM
        _pipe.enable_attention_slicing()
        _pipe.vae = _pipe.vae.to(dtype=torch.float16)  # align VAE biases with fp16 inputs
        logger.info("Pipeline loaded with CPU offload.")
    return _pipe


def generate_image_local(prompt: str, output_filename: str) -> str:
    """
    Generate image locally using SDXL-Turbo.
    SDXL-Turbo uses guidance_scale=0.0 and requires only 1-4 steps.
    Returns the saved file path.
    """
    pipe = _get_pipeline()
    logger.info(f"  Local generation: {output_filename}")

    result = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=IMAGE_INFERENCE_STEPS,
        guidance_scale=IMAGE_GUIDANCE_SCALE,
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT,
    )
    image: Image.Image = result.images[0]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(OUTPUT_DIR, output_filename)
    image.save(filepath, format="PNG")
    logger.info(f"  Saved: {filepath}")
    return filepath


# ---------------------------------------------------------------------------
# API backend — HuggingFace Inference API
# ---------------------------------------------------------------------------

HF_API_URL = f"https://api-inference.huggingface.co/models/{IMAGE_MODEL}"


def generate_image_api(prompt: str, output_filename: str) -> str:
    """
    Call HuggingFace Inference API for image generation.
    Handles 503 (model cold start) with extended waits.
    Returns the saved file path.
    """
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "negative_prompt": NEGATIVE_PROMPT,
            "num_inference_steps": IMAGE_INFERENCE_STEPS,
            "guidance_scale": IMAGE_GUIDANCE_SCALE,
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
        },
    }

    for attempt in range(3):
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=120)
        if response.status_code == 200:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            filepath = os.path.join(OUTPUT_DIR, output_filename)
            with open(filepath, "wb") as f:
                f.write(response.content)
            return filepath
        elif response.status_code == 503:
            wait = 20 * (attempt + 1)
            logger.warning(f"HF API model loading, waiting {wait}s (attempt {attempt + 1})...")
            time.sleep(wait)
        else:
            logger.warning(f"HF API error {response.status_code} on attempt {attempt + 1}")
            time.sleep(2 ** attempt)

    raise RuntimeError(f"Image generation via API failed after 3 attempts: {response.status_code}")


# ---------------------------------------------------------------------------
# Dispatcher & batch generator
# ---------------------------------------------------------------------------


def generate_image(prompt: str, scene_index: int, session_id: str) -> str:
    """
    Generate one image using the configured backend.
    Returns a relative path suitable for serving via /static/.
    """
    filename = f"{session_id}_scene_{scene_index:02d}.png"

    if IMAGE_GEN_MODE == "local":
        filepath = generate_image_local(prompt, filename)
    else:
        filepath = generate_image_api(prompt, filename)

    # Return URL path for HTML src attribute (static mount is at /static/)
    return f"/static/generated/{filename}"


def generate_all_images(scenes: list[dict], session_id: str) -> list[dict]:
    """
    Generate images for all scenes. Adds 'image_path' key to each scene dict.
    """
    for scene in scenes:
        prompt = scene.get("final_prompt") or scene.get("visual_prompt", "")
        try:
            scene["image_path"] = generate_image(
                prompt=prompt,
                scene_index=scene["index"],
                session_id=session_id,
            )
        except Exception as e:
            logger.error(f"Image generation failed for scene {scene['index']}: {e}")
            scene["image_path"] = None  # Graceful degradation — show placeholder in UI
    return scenes
