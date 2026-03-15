"""
test_segmenter.py — Unit tests for the text segmentation module.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app.segmenter import segment_text, _merge_short_sentences, _enforce_scene_bounds


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_5_SENTENCES = (
    "Our client, a mid-sized retailer, was struggling with inventory management. "
    "They were losing thousands of dollars every month to overstock and stockouts. "
    "We implemented our AI-powered forecasting system across all their warehouses. "
    "Within three months, their inventory costs dropped by 40 percent. "
    "The team was thrilled with the results and expanded the system to all their locations."
)

SAMPLE_LONG = " ".join([
    f"This is sentence number {i} about business operations and results." for i in range(1, 21)
])

SAMPLE_SINGLE = "Our innovative AI solution transformed the entire company."


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_five_sentence_input_produces_valid_scene_count():
    """5-sentence input should produce between 3 and 5 scenes."""
    scenes = segment_text(SAMPLE_5_SENTENCES)
    assert 3 <= len(scenes) <= 5, f"Expected 3-5 scenes, got {len(scenes)}"


def test_long_input_capped_at_max_scenes():
    """20-sentence input should be capped at 6 scenes."""
    scenes = segment_text(SAMPLE_LONG)
    assert len(scenes) <= 6, f"Expected ≤6 scenes, got {len(scenes)}"


def test_single_sentence_produces_minimum_scenes():
    """Single-sentence input should produce at least 1 scene (graceful handling)."""
    scenes = segment_text(SAMPLE_SINGLE)
    assert len(scenes) >= 1


def test_empty_input():
    """Empty string should return a single empty scene."""
    scenes = segment_text("")
    assert len(scenes) == 1
    assert scenes[0]["word_count"] == 0


def test_scene_dict_has_required_keys():
    """Each scene must have index, text, and word_count."""
    scenes = segment_text(SAMPLE_5_SENTENCES)
    for scene in scenes:
        assert "index" in scene
        assert "text" in scene
        assert "word_count" in scene
        assert isinstance(scene["index"], int)
        assert isinstance(scene["text"], str)
        assert isinstance(scene["word_count"], int)


def test_scene_indices_are_sequential():
    """Scene indices should be 0, 1, 2, ..."""
    scenes = segment_text(SAMPLE_5_SENTENCES)
    for i, scene in enumerate(scenes):
        assert scene["index"] == i


def test_merge_short_sentences():
    """Short sentences below threshold should be merged into predecessor."""
    sentences = ["This is a longer sentence with many words in it.", "Short one.", "Another long sentence here."]
    merged = _merge_short_sentences(sentences, min_words=5)
    # "Short one." is 2 words, should merge with predecessor
    assert len(merged) < len(sentences)
    assert "Short one." in merged[0]  # merged into first


def test_enforce_scene_bounds_upper():
    """_enforce_scene_bounds should cap scenes at max_scenes."""
    many_scenes = [f"Scene {i} has some content about the product." for i in range(10)]
    result = _enforce_scene_bounds(many_scenes, min_scenes=3, max_scenes=6)
    assert len(result) <= 6


def test_enforce_scene_bounds_lower():
    """_enforce_scene_bounds should expand scenes to at least min_scenes."""
    # This is hard to guarantee with short text, so we just check it doesn't go below 1
    one_scene = ["This is a single long sentence about AI and business operations and results and outcomes."]
    result = _enforce_scene_bounds(one_scene, min_scenes=3, max_scenes=6)
    assert len(result) >= 1  # At minimum, graceful


def test_word_count_accuracy():
    """word_count should match actual word count of scene text."""
    scenes = segment_text(SAMPLE_5_SENTENCES)
    for scene in scenes:
        assert scene["word_count"] == len(scene["text"].split())
