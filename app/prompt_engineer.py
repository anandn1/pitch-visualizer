"""
prompt_engineer.py — Transform narrative scenes into rich visual prompts using Gemini.

Pipeline per scene:
  1. Gemini generates a visual prompt + detects sentiment mood in ONE API call.
  2. Final prompt = LLM output + mood_modifier + style_suffix.
  3. Fallback: rule-based prompt from spaCy nouns/verbs if Gemini fails.
  4. Optional second pass: enforce_visual_consistency() for cross-panel coherence.
"""

import time
import logging
from typing import Optional
import google.generativeai as genai
import spacy

from app.config import GEMINI_API_KEY, STYLE_PRESETS

logger = logging.getLogger(__name__)

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
_model = genai.GenerativeModel("gemini-2.0-flash")

# Lazy-load spaCy for fallback
_nlp: Optional[object] = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ---------------------------------------------------------------------------
# Meta-prompt template — the core creative engine
# ---------------------------------------------------------------------------

_META_PROMPT = """\
You are a visual scene director and sentiment analyst. Return a JSON object with exactly three keys: "visual_prompt", "mood_modifier", "sentiment".

SENTIMENT → MOOD MODIFIER (output the string verbatim):
- NEGATIVE_HIGH (crisis, failure, overwhelm, frustration, chaos, desperation) → "dramatic moody lighting, tense atmosphere, desaturated cool tones with deep shadows"
- NEGATIVE_LOW (struggle, challenge, uncertainty, concern, difficulty) → "neutral overcast lighting, contemplative atmosphere, muted color palette"
- NEUTRAL (transition, process description, factual statement) → "neutral overcast lighting, contemplative atmosphere, muted color palette"
- POSITIVE_LOW (early progress, cautious optimism, relief, initial improvement) → "soft warm lighting, pleasant atmosphere, gentle warm tones"
- POSITIVE_HIGH (triumph, celebration, major success, transformation complete) → "bright warm golden lighting, vibrant uplifting atmosphere, saturated warm colors"

VISUAL PROMPT: Translate business language into a concrete scene — specify setting, people with expressions/actions, lighting, shot type. NEVER use text, numbers, charts, or graphs. Use visual metaphors (growth → ascending staircase). Each scene must have a distinct setting and shot type. Under 120 words.

Style: {style_description}

Example:
Input: "Our client was drowning in manual spreadsheets. Twelve people working eighteen-hour days couldn't keep up. Errors were multiplying and morale had collapsed."
Output: {{"visual_prompt": "A dimly lit open-plan office at midnight, twelve exhausted workers hunched over glowing screens surrounded by towering stacks of paper folders, heads in hands, empty coffee cups scattered across cluttered desks, fluorescent lights flickering overhead, wide shot emphasizing the overwhelming scale of disorganization", "mood_modifier": "dramatic moody lighting, tense atmosphere, desaturated cool tones with deep shadows", "sentiment": "NEGATIVE_HIGH"}}

Input: "{scene_text}"
Output:"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_visual_prompt(scene_text: str, style_key: str = "digital_art") -> dict:
    """
    Use Gemini to transform a narrative scene into a detailed visual prompt.
    Returns dict with 'visual_prompt', 'mood_modifier', and 'final_prompt'.
    Falls back to rule-based builder if Gemini fails.
    """
    style_description = STYLE_PRESETS.get(style_key, STYLE_PRESETS["digital_art"])
    prompt = _META_PROMPT.format(
        style_description=style_description,
        scene_text=scene_text,
    )

    result = _call_gemini_with_retry(prompt)

    if result:
        visual_prompt = result.get("visual_prompt", "").strip()
        mood_modifier = result.get("mood_modifier", "").strip()
        sentiment = result.get("sentiment", "NEUTRAL").strip()
    else:
        logger.warning("Gemini failed, using rule-based fallback.")
        visual_prompt = _fallback_prompt(scene_text)
        mood_modifier = "neutral overcast lighting, contemplative atmosphere, muted color palette"
        sentiment = "NEUTRAL"

    style_suffix = STYLE_PRESETS.get(style_key, "")
    final_prompt = f"{visual_prompt}, {mood_modifier}, {style_suffix}"

    return {
        "visual_prompt": visual_prompt,
        "mood_modifier": mood_modifier,
        "sentiment": sentiment,
        "final_prompt": final_prompt,
    }


def generate_all_prompts(scenes: list[dict], style_key: str = "digital_art") -> list[dict]:
    """
    Process all scenes. Returns scenes list with added prompt keys per scene.
    Adds: 'visual_prompt', 'mood_modifier', 'final_prompt'.
    """
    for scene in scenes:
        logger.info(f"  Generating prompt for scene {scene['index']}...")
        prompt_data = generate_visual_prompt(scene["text"], style_key=style_key)
        scene.update(prompt_data)
        # Delay to stay under Gemini free tier (10 RPM = 1 call per 6s, using 8s for headroom)
        time.sleep(8)
    return scenes


def enforce_visual_consistency(scenes: list[dict], style_key: str = "digital_art") -> list[dict]:
    """
    Post-process prompts via a second Gemini pass to inject a shared consistency prefix
    (color palette, recurring characters/environment). Prepended to all final_prompts.
    """
    if len(scenes) < 2:
        return scenes

    snippets = "\n".join(
        f"{s['index']}: {' '.join(s.get('visual_prompt', '').split()[:20])}"
        for s in scenes
    )
    consistency_meta = f"""\
Storyboard scenes (truncated):
{snippets}

Return a single consistency prefix (under 25 words) covering shared color palette and environment tone to prepend to all image prompts. Output the prefix only, no explanation.
"""
    try:
        response = _model.generate_content(consistency_meta)
        prefix = response.text.strip().strip('"').strip("'")
        logger.info(f"Consistency prefix: {prefix}")
        for scene in scenes:
            old = scene.get("final_prompt", "")
            scene["final_prompt"] = f"{prefix}, {old}"
            scene["consistency_prefix"] = prefix
    except Exception as e:
        logger.warning(f"Consistency pass failed: {e}")

    return scenes


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _call_gemini_with_retry(prompt: str, retries: int = 3, backoff: float = 2.0) -> Optional[dict]:
    """Call Gemini and parse JSON response. Returns dict or None on failure."""
    import json

    for attempt in range(retries):
        try:
            response = _model.generate_content(prompt)
            text = response.text.strip()
            # Strip markdown fences if model adds them
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error on attempt {attempt + 1}: {e}")
        except Exception as e:
            logger.warning(f"Gemini API error on attempt {attempt + 1}: {e}")
            if attempt < retries - 1:
                # For 429 rate-limit errors, respect the retry_delay from the response
                wait = backoff * (attempt + 1)
                e_str = str(e)
                if "429" in e_str or "quota" in e_str.lower() or "rate" in e_str.lower():
                    import re
                    match = re.search(r"retry[_\s]delay[^\d]*(\d+)", e_str, re.IGNORECASE)
                    wait = int(match.group(1)) if match else 30
                    logger.warning(f"Rate limit hit — waiting {wait}s before retry")
                time.sleep(wait)

    return None


def _fallback_prompt(scene_text: str) -> str:
    """Rule-based prompt builder using spaCy noun/verb extraction."""
    nlp = _get_nlp()
    doc = nlp(scene_text)
    nouns = [t.text for t in doc if t.pos_ == "NOUN"][:4]
    verbs = [t.text for t in doc if t.pos_ == "VERB"][:3]

    subjects = ", ".join(nouns) if nouns else "people"
    actions = ", ".join(verbs) if verbs else "working"

    return (
        f"A professional business scene depicting {subjects} with people {actions}, "
        f"modern office environment, dramatic cinematic lighting, high contrast, "
        f"wide angle shot, sharp focus"
    )
