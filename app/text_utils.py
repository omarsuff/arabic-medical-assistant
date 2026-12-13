"""Text normalization helpers so Arabic and English names match reliably."""
from __future__ import annotations

import re

_ARABIC_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_ARABIC_LETTER_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
})
# Honorifics that users may or may not type ("Dr. Sarah", "الدكتورة سارة").
_TITLES = {
    "dr", "doctor", "doc", "prof", "professor",
    "د", "دكتور", "دكتوره", "الدكتور", "الدكتوره", "دكتورة", "الدكتورة", "طبيب", "الطبيب", "طبيبه", "الطبيبه",
}
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)

ARABIC_CHARS = re.compile(r"[؀-ۿ]")


def normalize(text: str) -> str:
    """Lower-case, strip Arabic diacritics/letter variants, punctuation and titles."""
    if not text:
        return ""
    text = _ARABIC_DIACRITICS.sub("", text)
    text = text.translate(_ARABIC_LETTER_MAP).lower()
    text = text.replace("-", " ").replace("_", " ")
    text = _PUNCT.sub(" ", text)
    tokens = [t for t in text.split() if t not in _TITLES]
    return " ".join(tokens)


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def is_arabic(text: str) -> bool:
    """True when most letters in the text are Arabic."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if ARABIC_CHARS.match(c))
    return arabic / len(letters) > 0.5
