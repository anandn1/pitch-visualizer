"""
test_prompt_engineer.py — Unit tests for prompt engineering module.
Mocks Gemini API calls to avoid requiring a live API key in CI.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock

# Business jargon that should NOT appear in generated visual prompts
BUSINESS_JARGON = ["revenue", "ROI", "KPI", "metrics", "synergy", "stakeholder", "leverage"]

SAMPLE_BUSINESS_TEXT = "Our revenue grew by 30% after implementing the new AI solution which improved ROI significantly."

MOCK_GEMINI_RESPONSE = {
    "visual_prompt": (
        "A team of professionals celebrating in a modern glass office, warm sunlight streaming through "
        "floor-to-ceiling windows, wide shot, people smiling, ascending bar charts replaced with "
        "a rising sun on the horizon, dynamic composition"
    ),
    "mood_modifier": "bright warm golden lighting, vibrant uplifting atmosphere, saturated warm colors",
}


def _make_mock_model(response_dict):
    """Create a mock Gemini model that returns the given dict as JSON."""
    import json
    mock_response = MagicMock()
    mock_response.text = json.dumps(response_dict)
    mock_model = MagicMock()
    mock_model.generate_content.return_value = mock_response
    return mock_model


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@patch("app.prompt_engineer._model")
def test_generate_visual_prompt_returns_nonempty(mock_model):
    """generate_visual_prompt should return a non-empty visual_prompt string."""
    mock_model.generate_content.return_value = MagicMock(
        text='{"visual_prompt": "A professional team in an office", "mood_modifier": "warm lighting"}'
    )
    from app.prompt_engineer import generate_visual_prompt
    result = generate_visual_prompt(SAMPLE_BUSINESS_TEXT, style_key="digital_art")
    assert result["visual_prompt"] != ""
    assert result["final_prompt"] != ""


@patch("app.prompt_engineer._model")
def test_visual_prompt_has_no_business_jargon(mock_model):
    """The visual prompt should not contain raw business jargon."""
    mock_model.generate_content.return_value = MagicMock(
        text='{"visual_prompt": "A glass office with celebrating team, warm sunlight", "mood_modifier": "warm lighting"}'
    )
    from app.prompt_engineer import generate_visual_prompt
    result = generate_visual_prompt(SAMPLE_BUSINESS_TEXT, style_key="digital_art")
    prompt_lower = result["visual_prompt"].lower()
    for jargon in BUSINESS_JARGON:
        assert jargon.lower() not in prompt_lower, f"Found business jargon '{jargon}' in prompt"


@patch("app.prompt_engineer._model")
def test_style_suffix_is_appended(mock_model):
    """The final_prompt should include the style preset suffix."""
    mock_model.generate_content.return_value = MagicMock(
        text='{"visual_prompt": "A team in office", "mood_modifier": "warm lighting"}'
    )
    from app.prompt_engineer import generate_visual_prompt
    from app.config import STYLE_PRESETS
    style_key = "digital_art"
    result = generate_visual_prompt(SAMPLE_BUSINESS_TEXT, style_key=style_key)
    assert STYLE_PRESETS[style_key] in result["final_prompt"]


@patch("app.prompt_engineer._model")
def test_mood_modifier_is_present(mock_model):
    """The result should always include a mood_modifier string."""
    mock_model.generate_content.return_value = MagicMock(
        text='{"visual_prompt": "A team celebrating", "mood_modifier": "bright warm golden lighting"}'
    )
    from app.prompt_engineer import generate_visual_prompt
    result = generate_visual_prompt(SAMPLE_BUSINESS_TEXT)
    assert "mood_modifier" in result
    assert result["mood_modifier"] != ""


@patch("app.prompt_engineer._model")
def test_fallback_on_gemini_failure(mock_model):
    """If Gemini fails, should fall back to rule-based prompt (non-empty string)."""
    mock_model.generate_content.side_effect = Exception("API error")
    from app.prompt_engineer import generate_visual_prompt
    result = generate_visual_prompt(SAMPLE_BUSINESS_TEXT, style_key="watercolor")
    assert result["visual_prompt"] != ""
    assert result["final_prompt"] != ""


@patch("app.prompt_engineer._model")
def test_generate_all_prompts_adds_keys(mock_model):
    """generate_all_prompts should add visual_prompt, mood_modifier, final_prompt to each scene."""
    mock_model.generate_content.return_value = MagicMock(
        text='{"visual_prompt": "A professional scene", "mood_modifier": "neutral lighting"}'
    )
    from app.prompt_engineer import generate_all_prompts
    scenes = [
        {"index": 0, "text": "Company grew fast.", "word_count": 3},
        {"index": 1, "text": "Team celebrated together.", "word_count": 3},
    ]
    result = generate_all_prompts(scenes, style_key="minimalist")
    for scene in result:
        assert "visual_prompt" in scene
        assert "mood_modifier" in scene
        assert "final_prompt" in scene
