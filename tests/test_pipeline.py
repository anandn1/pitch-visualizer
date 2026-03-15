"""
test_pipeline.py — End-to-end pipeline test with mocked external services.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock
from PIL import Image
import tempfile


SAMPLE_NARRATIVE = (
    "Our client, a mid-sized retailer, was struggling with inventory management. "
    "They were losing thousands of dollars every month to overstock and stockouts. "
    "We implemented our AI-powered forecasting system. "
    "Within three months, their inventory costs dropped by 40 percent. "
    "The team was thrilled with the results and expanded the system to all their locations."
)


def _mock_generate_content(prompt_text):
    """Returns a mock Gemini response."""
    import json
    mock = MagicMock()
    mock.text = json.dumps({
        "visual_prompt": "A professional team in a modern office with warm sunlight",
        "mood_modifier": "bright warm golden lighting, vibrant atmosphere",
    })
    return mock


def _make_placeholder_image(filepath: str):
    """Save a small red placeholder PNG."""
    img = Image.new("RGB", (64, 64), color=(180, 60, 60))
    img.save(filepath, format="PNG")
    return filepath


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_full_pipeline_data_structure():
    """
    Full pipeline (segment → prompts → images) should return a list of scene dicts
    with all required keys.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Patch Gemini
        with patch("app.prompt_engineer._model") as mock_model, \
             patch("app.image_generator.generate_image_local") as mock_img_gen:

            mock_model.generate_content.side_effect = _mock_generate_content

            # Mock image generation: save a placeholder and return relative path
            call_count = [0]
            def fake_generate(prompt, filename):
                call_count[0] += 1
                path = os.path.join(tmpdir, filename)
                _make_placeholder_image(path)
                return path

            mock_img_gen.side_effect = fake_generate

            # Also patch OUTPUT_DIR to tmpdir
            with patch("app.image_generator.OUTPUT_DIR", tmpdir), \
                 patch("app.image_generator.IMAGE_GEN_MODE", "local"):

                from app.segmenter import segment_text
                from app.prompt_engineer import generate_all_prompts
                from app.image_generator import generate_all_images

                scenes = segment_text(SAMPLE_NARRATIVE)
                assert 3 <= len(scenes) <= 6

                scenes = generate_all_prompts(scenes, style_key="digital_art")
                scenes = generate_all_images(scenes, session_id="test_sess")

                # Validate structure
                for scene in scenes:
                    assert "index" in scene
                    assert "text" in scene
                    assert "word_count" in scene
                    assert "visual_prompt" in scene
                    assert "mood_modifier" in scene
                    assert "final_prompt" in scene
                    assert "image_path" in scene


def test_pipeline_scene_count_is_valid():
    """Pipeline should always produce between 3 and 6 scenes from sample narrative."""
    with patch("app.prompt_engineer._model") as mock_model, \
         patch("app.image_generator.generate_image_local") as mock_img:

        mock_model.generate_content.side_effect = _mock_generate_content
        mock_img.return_value = "/static/generated/test.png"

        from app.segmenter import segment_text
        scenes = segment_text(SAMPLE_NARRATIVE)
        assert 3 <= len(scenes) <= 6


def test_storyboard_context_structure():
    """build_storyboard_context should return all keys required by the template."""
    from app.storyboard import build_storyboard_context, create_session_id

    session_id = create_session_id()
    assert len(session_id) == 10

    scenes = [
        {"index": 0, "text": "Scene one text.", "word_count": 3,
         "visual_prompt": "...", "mood_modifier": "...", "final_prompt": "...", "image_path": None}
    ]
    context = build_storyboard_context(scenes, style_key="digital_art", input_text="Hello world")
    assert "scenes" in context
    assert "style" in context
    assert "style_label" in context
    assert "total_scenes" in context
    assert "title_preview" in context
    assert context["total_scenes"] == 1
