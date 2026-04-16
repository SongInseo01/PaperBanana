"""
Helpers for converting verbose figure descriptions into compact local image prompts.
"""

from __future__ import annotations

import re


DEFAULT_NEGATIVE_PROMPT = (
    "figure title, caption text, paragraph text, watermark, gibberish text, duplicated labels, "
    "photorealism, glossy 3d render, clutter, noisy texture, messy background"
)


def clean_text(text: str) -> str:
    text = str(text or "")
    text = text.replace("```", " ")
    text = text.replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clamp_words(text: str, *, max_words: int, max_chars: int) -> str:
    text = clean_text(text)
    if not text:
        return ""

    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    if len(text) > max_chars:
        text = text[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:- ")
    return text.strip(" ,;:-")


def parse_render_prompt_response(raw_text: str) -> tuple[str, str]:
    text = clean_text(raw_text)
    prompt = ""
    avoid = ""

    for part in re.split(r"(?:\s|^)(PROMPT:|AVOID:)", text, flags=re.IGNORECASE):
        if not part:
            continue
        normalized = part.strip()
        if normalized.upper().startswith("PROMPT:"):
            prompt = normalized.split(":", 1)[1].strip()
        elif normalized.upper().startswith("AVOID:"):
            avoid = normalized.split(":", 1)[1].strip()

    if not prompt:
        match = re.search(r"PROMPT:\s*(.*?)(?:\s+AVOID:|$)", text, flags=re.IGNORECASE)
        if match:
            prompt = match.group(1).strip()
    if not avoid:
        match = re.search(r"AVOID:\s*(.*)$", text, flags=re.IGNORECASE)
        if match:
            avoid = match.group(1).strip()

    if not prompt:
        lines = [line.strip(" -") for line in text.splitlines() if line.strip()]
        if lines:
            prompt = lines[0]
        if len(lines) > 1:
            avoid = lines[1]

    prompt = clamp_words(prompt, max_words=72, max_chars=420)
    avoid = clamp_words(avoid, max_words=24, max_chars=180)
    return prompt, avoid


def build_fallback_render_prompt(
    *,
    caption: str,
    description: str,
    critic_suggestions: str = "",
    preserve_existing: bool = False,
) -> tuple[str, str]:
    pieces: list[str] = []
    if preserve_existing:
        pieces.append("preserve the current layout and fix only the noted issues")
    if caption:
        pieces.append(caption)
    if critic_suggestions and critic_suggestions.strip() != "No changes needed.":
        pieces.append(f"fixes: {critic_suggestions}")
    if description:
        pieces.append(description)

    prompt = "; ".join(piece for piece in pieces if piece)
    prompt = clamp_words(prompt, max_words=72, max_chars=420)
    return prompt, DEFAULT_NEGATIVE_PROMPT


def merge_negative_prompt(extra_avoid_text: str) -> str:
    extra = clamp_words(extra_avoid_text, max_words=24, max_chars=180)
    if not extra:
        return DEFAULT_NEGATIVE_PROMPT
    merged = f"{DEFAULT_NEGATIVE_PROMPT}, {extra}"
    return clamp_words(merged, max_words=48, max_chars=260)


def preview_text(text: str, *, max_chars: int = 180) -> str:
    text = clean_text(text)
    if len(text) <= max_chars:
        return text
    shortened = text[: max_chars - 3].rsplit(" ", 1)[0].rstrip(",;:- ")
    return f"{shortened}..."
