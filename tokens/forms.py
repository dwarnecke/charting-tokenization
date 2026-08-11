__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import json
import string
from pathlib import Path

from tables.note_events import NoteEvents
from tokens.form import Form
from tokens.text import clean_text
from tokens.tokens import Tokens


class Forms:
    """Set of word forms and their counts for unigram tokenization."""

    def __init__(self, notes: NoteEvents, tokens: Tokens, max_len: int = 16):
        """Initialize the set of forms with an empty dictionary.

        :param tokens: Tokens registry passed through to each Form
        :param max_len: Maximum length of any token, default 16
        """
        self._tokens = tokens
        self._forms = {}

        for text in notes.data["TEXT"].dropna():
            text = clean_text(str(text))
            for form_str in text.split():
                if form_str in self._forms:
                    form = self._forms[form_str]
                    form.increment()
                else:
                    form = Form(form_str, self._tokens, max_len=max_len)
                    self._forms[form_str] = form

    def get(self, form_str: str) -> Form:
        """Get the Form object for a string if it exists.

        :param form_str: String of form to get
        :return: Form object for the string if it exists, None otherwise
        """
        return self._forms[form_str] if form_str in self._forms else None

    def register(self, form_str: str) -> Form:
        """Register a new form using only existing tokens.

        :param form_str: String key and text of the form to register
        :return: New registered Form object
        """
        if form_str in self._forms:
            return self._forms[form_str]
        form = Form(form_str, self._tokens, init_tokens=False)
        form.tokenize()
        self._forms[form_str] = form
        return form

    def probabilize(self):
        """Probabilize the forms in the set for expected counts calculation."""
        for form in self._forms.values():
            form.probabilize()

    def expect(self):
        """Count the number of expected token appearances for the form segmentations."""
        for form in self._forms.values():
            form.expect()

    def tokenize(self):
        """Find the Viterbi best tokenization for every form in the set."""
        for form in self._forms.values():
            form.tokenize()

    def __iter__(self):
        """Iterate over the form values in the set.

        :return: Iterator over Form objects
        """
        return iter(self._forms.values())

    def __len__(self):
        """Get the number of forms in the set.

        :return: Number of forms of the set
        """
        return len(self._forms)
    
    def __contains__(self, form_str: str) -> bool:
        """Check if a form string is in the set.

        :param form_str: String of the form to check
        :return: True if the form string is in the set, False otherwise
        """
        return form_str in self._forms

    def save(self) -> list:
        """Serialize the form set to a plain list.

        :return: List of form record dicts, one per form
        """
        return [form.save() for form in self._forms.values()]

    @classmethod
    def load(cls, data: list, tokens: Tokens) -> "Forms":
        """Reconstruct a Forms object from a plain list.

        :param data: List previously produced by save
        :param tokens: Tokens registry the forms belong to
        :return: Reconstructed Forms object with saved statistics
        """
        forms = object.__new__(cls)
        forms._tokens = tokens
        forms._forms = {fd["text"]: Form.load(fd, tokens) for fd in data}
        return forms
