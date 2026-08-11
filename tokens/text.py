__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import re
from re import Match

# Pre-compiled patterns applied during text normalization
_PLACEHOLDER_PATTERN = re.compile(r"\[\*\*(\w+)\*\*\]")
_ABBR_PATTERN = re.compile(r"\w[^\w\s]\w")
_PUNCT_PATTERN = re.compile(r"([^\w\s])")
_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize and split a raw note string before substring extraction.

    :param text: Raw clinical note text from MIMIC NOTEEVENTS
    :return: Whitespace-normalized string with punctuation separated
    """

    # Split punctuation from words but protect placeholders and abbreviations
    text, protected = _shield_tokens(text)
    text = text.lower()
    text = _split_punctuation(text)
    text = _restore_tokens(text, protected)
    return text


def _shield_tokens(text: str) -> tuple[str, dict[str, str]]:
    """Replace punctuation-sensitive tokens with keys to protect from splitting.

    :param text: Raw note text to scan for shieldable tokens
    :return: Text with protected spans replaced by keys, and the key-original mapping
    """
    protected = {}

    def _protect_placeholder(match: Match) -> str:
        key = f"__SHLD{len(protected)}__"
        protected[key] = match.group(0)
        return key

    def _protect_abbreviation(match: Match) -> str:
        chunk = match.group(0)
        if _ABBR_PATTERN.search(chunk):
            key = f"__SHLD{len(protected)}__"
            protected[key] = chunk
            return key
        return chunk

    # Shield placeholders first so abbreviation pass do not split their punctuation
    text = _PLACEHOLDER_PATTERN.sub(_protect_placeholder, text)
    text = re.sub(r"\S+", _protect_abbreviation, text)
    return text, protected


def _split_punctuation(text: str) -> str:
    """Separate punctuation from adjacent words and normalize whitespace.

    :param text: Text whose protected spans have already been shielded
    :return: Text with punctuation separated and whitespace collapsed
    """
    text = _PUNCT_PATTERN.sub(r" \1 ", text)
    text = _SPACE_PATTERN.sub(" ", text).strip()
    return text


def _restore_tokens(text: str, protected: dict[str, str]) -> str:
    """Replace shield keys with their original strings.

    :param text: Text containing shield keys from :meth:`_shield_tokens`
    :param protected: Mapping returned by :meth:`_shield_tokens`
    :return: Text with all original shielded spans restored
    """
    for key, original in reversed(protected.items()):
        text = text.replace(key.lower(), original)
    return text
