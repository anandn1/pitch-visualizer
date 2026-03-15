# The Pitch Visualizer: From Words to Storyboard

## Description

The Pitch Visualizer is an AI-powered FastAPI web service that transforms narrative text (business pitches, customer success stories) into a visual storyboard. It segments your text into key scenes, uses Gemini 2.0 Flash to craft detailed image generation prompts, and generates an image for each scene using SDXL-Turbo locally on your GPU.

## Architecture

```
Input Text
    │
    ▼
spaCy Segmentation  →  3-6 logical scenes
    │
    ▼
Gemini 2.0 Flash  →  Visual Prompt + Mood Modifier per scene
    │
    ▼
Consistency Pass (Gemini)  →  Shared color palette / environment prefix
    │
    ▼
SDXL-Turbo (local GPU)  →  PNG image per scene
    │
    ▼
Jinja2 HTML Storyboard  →  Interactive web viewer
```

## Features

- Narrative segmentation into 3-6 logical scenes (spaCy)
- LLM-powered prompt engineering (Gemini 2.0 Flash)
- Sentiment-based mood modulation per scene (integrated in Gemini call)
- Cross-panel visual consistency enforcement via secondary Gemini pass
- 5 user-selectable visual styles (Digital Art, Photorealistic, Watercolor, Comic Book, Minimalist)
- Ultra-fast local image generation (SDXL-Turbo, 4 steps, ~1-2s/image)
- Premium dark-themed web UI with lightbox image viewer

## Setup

### Prerequisites

- Python 3.10+ (tested on 3.13.12)
- NVIDIA GPU with 6GB+ VRAM (tested on RTX 5050, 7.5 GiB usable VRAM)
- [uv](https://github.com/astral-sh/uv) package manager
- Gemini API key (free at https://aistudio.google.com/apikey)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/pitch-visualizer.git
cd pitch-visualizer

# Create virtual environment and install dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Download spaCy language model
python -m spacy download en_core_web_sm

# Set up environment variables
cp .env.example .env
# Edit .env — add your GEMINI_API_KEY
```

### Running

```bash
source .venv/bin/activate
uvicorn app.main:app --reload --port 8000
# Open http://localhost:8000
```

The SDXL-Turbo model (~6GB) will be auto-downloaded from HuggingFace on first run.

### Running Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

---

## Design Choices

### Prompt Engineering Methodology

Raw narrative sentences fail catastrophically as image generation prompts. Business language is inherently abstract ("revenue increased 30%", "improved ROI") — concepts that have no visual representation. The solution is a **visual imagination layer**: Gemini acts as a scene director that translates abstract business outcomes into concrete spatial narratives.

The meta-prompt enforces strict rules:
1. No text/numbers/charts in the visual scene
2. Abstract metrics → visual metaphors (growth = rising sun, ascending staircase)
3. Always specify: subjects + actions, setting/location, lighting, composition

**Three-layer prompt composition**: `{LLM visual prompt}` + `{mood modifier}` + `{style suffix}`

Mood and visual prompt are generated in a single Gemini API call (JSON response) to minimize latency and avoid loading a separate sentiment model.

### Segmentation Strategy

spaCy sentence tokenization provides the baseline. Two post-processing passes enforce quality:
1. **Short-sentence merging** (<8 words): prevents fragmented, context-free scene descriptions
2. **Scene count enforcement**: 3-6 is the optimal range — fewer than 3 makes a trivial storyboard; more than 6 is visually overwhelming and exceeds GPU memory budget in a single request

### Visual Consistency

A secondary Gemini pass analyzes all generated prompts together and extracts a "consistency prefix" (shared color palette, recurring character descriptions, environment tone) that is prepended to every prompt. This ensures panels feel like they belong to the same visual narrative.

**Known limitation**: without ControlNet or fine-tuning, character faces/appearances are not truly consistent across panels. This is a diffusion model limitation, not a prompt engineering issue.

### SDXL-Turbo Choice

SDXL-Turbo uses adversarial distillation to produce quality images in 1-4 inference steps with `guidance_scale=0.0`. This makes generation ~10-20x faster than standard SDXL while remaining within 8GB VRAM (~2-3s/image at 4 steps). The tradeoff is slightly less photorealism compared to full SDXL with 25-50 steps, which is acceptable for storyboard previews.

### Sentiment-to-Mood Mapping

Rather than deploying a separate DistilBERT model, Gemini performs sentiment classification and returns a `mood_modifier` string in the same JSON response as the visual prompt. The modifier drives lighting and color temperature:

| Sentiment | Confidence | Modifier |
|-----------|-----------|---------|
| Positive | >0.9 | Bright warm golden lighting, vibrant warm colors |
| Positive | <0.9 | Soft warm lighting, gentle tones |
| Negative | >0.9 | Dramatic moody lighting, desaturated cool tones |
| Negative | <0.9 | Neutral overcast lighting, muted palette |
