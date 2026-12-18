import html
import re
import unicodedata

TELEGRAM_TEXT_LIMIT = 4096

MIN_LETTERS_FOR_LANGUAGE_CHECK = 12
MOSTLY_LATIN_RATIO = 0.8
SPOKEN_CYRILLIC_RATIO = 0.4

_BULLET_PATTERN = re.compile(r"^\s*(?:[-*]|\d{1,2}[.)])\s+", re.MULTILINE)
_THOUGHT_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SUMMARY_LABEL_PATTERN = re.compile(r"^(?:summary|вижимка|стисла вижимка)\s*:\s*", re.IGNORECASE)


def _letters(text: str) -> list[str]:
    return [char for char in text if char.isalpha()]


def _is_latin(char: str) -> bool:
    return unicodedata.name(char, "").startswith("LATIN ")


def _is_cyrillic(char: str) -> bool:
    return "\u0400" <= char <= "\u04ff"


def is_suspiciously_english(text: str) -> bool:
    """A Groq transcript that is almost all Latin is often a wrong English decode of Ukrainian/Russian speech."""
    letters = _letters(text)
    if len(letters) < MIN_LETTERS_FOR_LANGUAGE_CHECK:
        return False
    latin = sum(1 for char in letters if _is_latin(char))
    return latin >= MOSTLY_LATIN_RATIO * len(letters)


def cyrillic_ratio(text: str) -> float:
    letters = _letters(text)
    if not letters:
        return 0.0
    return sum(1 for char in letters if _is_cyrillic(char)) / len(letters)


def normalize_bullets(text: str) -> str:
    return _BULLET_PATTERN.sub("• ", text or "").strip()


def format_summary(text: str) -> str:
    """Turn a model answer into a short lead sentence plus bullet points."""
    cleaned = _THOUGHT_PATTERN.sub("", text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    cleaned = _SUMMARY_LABEL_PATTERN.sub("", normalize_bullets(cleaned)).strip()
    if not cleaned or "•" in cleaned or len(cleaned) < 180:
        return cleaned
    sentences = [part.strip() for part in re.split(r"(?<=[.!?…])\s+", cleaned) if part.strip()]
    if len(sentences) < 2:
        return cleaned
    lead, *points = sentences
    return lead + "\n" + "\n".join(f"• {point}" for point in points[:6])


def rich_html(text: str) -> str:
    """Plain transcript as rich-message HTML, which can hold the whole voice note in one bubble."""
    return html.escape(text).replace("\n", "<br>")


def split_for_telegram(text: str, limit: int = TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Split text into message-sized chunks, preferring line and word boundaries."""
    chunks: list[str] = []
    remaining = text.strip()
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = max(window.rfind("\n"), window.rfind(" "))
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks
