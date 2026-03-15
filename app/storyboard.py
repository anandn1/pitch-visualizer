"""
storyboard.py — Session management and template context builder.
"""

import uuid


def create_session_id() -> str:
    """Generate a short unique session identifier."""
    return uuid.uuid4().hex[:10]


def build_storyboard_context(
    scenes: list[dict], style_key: str, input_text: str = ""
) -> dict:
    """
    Build the Jinja2 template context dict for storyboard.html.
    """
    # Preview title from the first 60 chars of input text
    preview = (input_text[:60] + "…") if len(input_text) > 60 else input_text

    # Style display names
    style_labels = {
        "digital_art": "Digital Art",
        "photorealistic": "Photorealistic",
        "watercolor": "Watercolor",
        "comic_book": "Comic Book",
        "minimalist": "Minimalist",
    }

    return {
        "scenes": scenes,
        "style": style_key,
        "style_label": style_labels.get(style_key, style_key.replace("_", " ").title()),
        "total_scenes": len(scenes),
        "title_preview": preview,
    }
