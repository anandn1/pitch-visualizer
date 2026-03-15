import os
from dotenv import load_dotenv

load_dotenv(override=True)

# --- API Keys ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
IMAGE_GEN_MODE = os.getenv("IMAGE_GEN_MODE", "local")  # "local" or "api"

# --- Visual Style Presets ---
STYLE_PRESETS = {
    "digital_art": "digital illustration, clean lines, vibrant colors, cinematic lighting, professional concept art",
    "photorealistic": "photorealistic, 8k, detailed, natural lighting, professional photography",
    "watercolor": "watercolor painting, soft edges, flowing colors, artistic, hand-painted aesthetic",
    "comic_book": "comic book style, bold outlines, dynamic composition, cel shading, graphic novel art",
    "minimalist": "minimalist illustration, flat design, limited color palette, clean composition, modern graphic design",
}

DEFAULT_STYLE = "digital_art"

# --- Image Generation ---
IMAGE_MODEL = "stabilityai/sdxl-turbo"
IMAGE_INFERENCE_STEPS = 4
IMAGE_GUIDANCE_SCALE = 0.0
IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512

# --- Paths ---
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static", "generated")

# --- Segmentation ---
MIN_SCENES = 3
MAX_SCENES = 6
SHORT_SENTENCE_THRESHOLD = 8  # words
