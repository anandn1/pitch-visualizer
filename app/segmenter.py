"""
segmenter.py — Narrative text → 3-6 logical scenes.

Pipeline:
  1. Tokenize into sentences via spaCy.
  2. Merge short consecutive sentences (< SHORT_THRESHOLD words) into predecessor.
  3. Enforce [MIN_SCENES, MAX_SCENES] bounds:
      - Too few: split longest sentence at clause boundaries.
      - Too many: merge shortest adjacent pairs by noun/verb overlap.
"""

import re
import spacy
from app.config import MIN_SCENES, MAX_SCENES, SHORT_SENTENCE_THRESHOLD

# Lazy-load spaCy model to avoid import-time delay
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def segment_text(text: str) -> list[dict]:
    """
    Segment input narrative text into 3-6 logical scenes.
    Returns list of scene dicts: {index, text, word_count}.
    """
    text = text.strip()
    if not text:
        return [{"index": 0, "text": text, "word_count": 0}]

    nlp = _get_nlp()
    doc = nlp(text)

    # Step 1: Sentence tokenisation
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

    if not sentences:
        return [{"index": 0, "text": text, "word_count": len(text.split())}]

    # Step 2: Merge short sentences
    sentences = _merge_short_sentences(sentences, SHORT_SENTENCE_THRESHOLD)

    # Step 3: Enforce scene count bounds
    scenes_text = _enforce_scene_bounds(sentences, MIN_SCENES, MAX_SCENES)

    return [
        {"index": i, "text": s, "word_count": len(s.split())}
        for i, s in enumerate(scenes_text)
    ]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _merge_short_sentences(sentences: list[str], min_words: int = 8) -> list[str]:
    """Merge sentences shorter than min_words into their predecessor."""
    if not sentences:
        return sentences

    merged = [sentences[0]]
    for sent in sentences[1:]:
        if len(sent.split()) < min_words and merged:
            merged[-1] = merged[-1].rstrip() + " " + sent
        else:
            merged.append(sent)
    return merged


def _enforce_scene_bounds(
    scenes: list[str], min_scenes: int = 3, max_scenes: int = 6
) -> list[str]:
    """Ensure scene count is within [min_scenes, max_scenes]."""
    scenes = _expand_to_min(scenes, min_scenes)
    scenes = _shrink_to_max(scenes, max_scenes)
    return scenes


def _expand_to_min(scenes: list[str], min_scenes: int) -> list[str]:
    """If fewer than min_scenes, split the longest scene at clause boundaries."""
    while len(scenes) < min_scenes:
        # Find the longest scene by word count
        idx = max(range(len(scenes)), key=lambda i: len(scenes[i].split()))
        parts = _split_at_clause(scenes[idx])
        if len(parts) <= 1:
            # Can't split further — pad with the same scene (edge case)
            break
        scenes = scenes[:idx] + parts + scenes[idx + 1:]
    return scenes


def _split_at_clause(text: str) -> list[str]:
    """
    Split text at clause boundaries: conjunctions and commas.
    Tries ', ' first, then ' and ', ' but ', ' so ', ' because '.
    """
    # Try splitting on sentence-boundary punctuation + conjunctions
    patterns = [
        r"(?<=\.) +",               # after period
        r", (?=(?:and|but|so|because|which|when|while|although|however) )",
        r" (?=and |but |so |because |however )",
        r"(?<=,) +",                # after any comma
    ]
    for pattern in patterns:
        parts = re.split(pattern, text, maxsplit=1)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) >= 2:
            return parts
    return [text]


def _overlap_score(a: str, b: str) -> int:
    """Count shared nouns/verbs (simple token overlap) between two strings."""
    nlp = _get_nlp()
    tokens_a = {t.lemma_.lower() for t in nlp(a) if t.pos_ in ("NOUN", "VERB")}
    tokens_b = {t.lemma_.lower() for t in nlp(b) if t.pos_ in ("NOUN", "VERB")}
    return len(tokens_a & tokens_b)


def _shrink_to_max(scenes: list[str], max_scenes: int) -> list[str]:
    """
    If more than max_scenes, iteratively merge the adjacent pair
    with the highest token overlap (most semantically related).
    """
    while len(scenes) > max_scenes:
        # Score all adjacent pairs
        best_idx = 0
        best_score = -1
        for i in range(len(scenes) - 1):
            score = _overlap_score(scenes[i], scenes[i + 1])
            # Tiebreak by preferring the shorter combined length (less info loss)
            if score > best_score or (
                score == best_score
                and len(scenes[i].split()) + len(scenes[i + 1].split())
                < len(scenes[best_idx].split()) + len(scenes[best_idx + 1].split())
            ):
                best_score = score
                best_idx = i
        merged = scenes[best_idx].rstrip() + " " + scenes[best_idx + 1]
        scenes = scenes[:best_idx] + [merged] + scenes[best_idx + 2:]
    return scenes
