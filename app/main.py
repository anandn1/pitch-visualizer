"""
main.py — FastAPI application entry point.
Routes: GET / (form), POST /generate (full pipeline).
"""

import os
import logging
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import OUTPUT_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="The Pitch Visualizer", version="1.0.0")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the input form page."""
    from app.config import STYLE_PRESETS, DEFAULT_STYLE
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "styles": list(STYLE_PRESETS.keys()), "default_style": DEFAULT_STYLE},
    )


@app.post("/generate", response_class=HTMLResponse)
async def generate_storyboard(
    request: Request,
    text: str = Form(...),
    style: str = Form("digital_art"),
):
    """Full pipeline: segment → prompt engineer → image generate → render storyboard."""
    from app.segmenter import segment_text
    from app.prompt_engineer import generate_all_prompts, enforce_visual_consistency
    from app.image_generator import generate_all_images
    from app.storyboard import create_session_id, build_storyboard_context

    logger.info(f"New request: style={style}, text_len={len(text)}")

    session_id = create_session_id()

    # Step 1: Segment text into scenes
    logger.info("Step 1: Segmenting text...")
    scenes = segment_text(text)
    logger.info(f"  → {len(scenes)} scenes extracted")

    # Step 2: Generate enhanced visual prompts via LLM
    logger.info("Step 2: Generating visual prompts via Gemini...")
    scenes = generate_all_prompts(scenes, style_key=style)

    # Step 2b: Enforce cross-panel visual consistency
    logger.info("Step 2b: Enforcing visual consistency...")
    scenes = enforce_visual_consistency(scenes, style_key=style)

    # Step 3: Generate images for each scene
    logger.info("Step 3: Generating images...")
    scenes = generate_all_images(scenes, session_id=session_id)

    # Step 4: Render storyboard
    logger.info("Step 4: Rendering storyboard...")
    context = build_storyboard_context(scenes, style_key=style, input_text=text)
    context["request"] = request
    return templates.TemplateResponse("storyboard.html", context)
