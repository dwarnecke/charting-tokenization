__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import json
import re
import pandas as pd
from pandas import DataFrame
from pathlib import Path
from re import Match

_PLACEHOLDER_PATTERN = re.compile(r"\[\*\*.*?\*\*\]", re.DOTALL)

_rules_path = Path(__file__).parent / "placeholders.json"
with _rules_path.open() as file:
    _rules = json.load(file)

_CATEGORY_KEYWORDS = list(_rules.items())


def _normalize_placeholder(match: Match) -> str:
    """Map a single de-id span to a category token.

    :param match: Regex match for one [** ... **] span
    :return: Category token string or empty string for blank spans
    """

    # Strip [** **] delimiters and normalize the text to get the core content
    content = match.group(0)[3:-3].strip()
    content = content.lower()
    if not content:
        return ""

    # Build the placeholder token based on the first matching prebuilt category keyword
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(keyword in content for keyword in keywords):
            return f"[**{category}**]"
    return ""


class NoteEvents:
    """Table of the note events table that contain charting notes."""

    def __init__(self, path: Path, rows: int = None):
        """Initialize the note events table.

        :param path: Path to the note events file
        :param rows: Number of rows to load, or None for all rows
        """
        self._path = path
        data = pd.read_csv(path, low_memory=False, nrows=rows)
        self._data = self.clean_data(data)

    def clean_data(self, data: DataFrame) -> DataFrame:
        """Normalize TEXT so every [** ... **] span becomes a generalized category token.

        :param data: Raw note events data with original TEXT column
        :return: Cleaned note events data with normalized TEXT column
        """
        texts = data["TEXT"].str
        texts = texts.replace(_PLACEHOLDER_PATTERN, _normalize_placeholder, regex=True)
        data["TEXT"] = texts
        return data

    @property
    def data(self) -> DataFrame:
        """Get the note events data.

        :return: Copy of the note events data
        """
        return self._data.copy()

    @property
    def admission_notes(self) -> dict[int, list[str]]:
        """Get all grouped notes of each hospital admission."""
        notes = {}
        for hadm_id, group in self._data.groupby("HADM_ID"):
            notes[hadm_id] = group["TEXT"].tolist()
        return notes
