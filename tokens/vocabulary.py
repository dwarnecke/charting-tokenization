__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import heapq
import json
import time
from pathlib import Path

from tables.note_events import NoteEvents
from tokens.forms import Forms
from tokens.text import clean_text
from tokens.tokens import Tokens


class Vocabulary:
    """Vocabulary of forms and tokens from the medical notes."""

    def __init__(
        self,
        notes: NoteEvents,
        vocab_size: int,
        trim_rate: float = 0.10,
        max_len: int = 16,
        min_count: int = 1,
    ):
        """Initialize the vocabulary by calculating the best unigram tokens.

        :param notes: NoteEvents object containing the note texts
        :param vocab_size: Maximum size of the vocabulary
        :param trim_rate: Percent of tokens to drop each iteration, default 0.10
        :param max_len: Maximum length of any token, default 16
        :param min_count: Minimum initial corpus count required to keep a token before EM trimming, default 1
        """

        # Initialize the tokens and forms from the notes data, timed separately since this stage has no progress output
        time0 = time.perf_counter()
        self._tokens = Tokens(max_len=max_len)
        self._forms = Forms(notes, self._tokens, max_len=max_len)
        delta = time.perf_counter() - time0
        print(
            f"  [init] {len(self._forms)} forms, {len(self._tokens)} tokens  ({delta:.2f}s)"
        )

        # Drop rare tokens up front so the EM trim loop starts from a far smaller vocabulary
        if min_count > 1:
            before_size = len(self._tokens)
            time0 = time.perf_counter()
            rare_tokens = [
                token
                for token in self._tokens.unpinned_tokens
                if token.count < min_count
            ]
            for token in rare_tokens:
                self._tokens.drop(token)
            delta = time.perf_counter() - time0
            print(
                f"  [min_count={min_count}] {before_size} -> {len(self._tokens)} tokens  ({delta:.2f}s)"
            )

        # Iteratively trim the vocabulary by dropping the lowest expected count tokens
        size_hat = len(self._tokens)
        iteration = 0
        while vocab_size < size_hat:
            size_hat0 = size_hat
            iteration += 1
            time0 = time.perf_counter()

            self._tokens.zero()
            self._tokens.probabilize()
            self._forms.probabilize()
            self._forms.expect()

            # Print here since the E-step forward-backward passes dominate iteration time
            e_step_delta = time.perf_counter() - time0
            print(f"    [iter {iteration}] e-step done  ({e_step_delta:.2f}s)")

            # Drop tokens with the lowest expected counts in the corpus
            unpinned_tokens = self._tokens.unpinned_tokens
            key = lambda token: token.expected_count
            drop_size = max(1, min(int(size_hat * trim_rate), size_hat - vocab_size))
            drop_tokens = heapq.nsmallest(drop_size, unpinned_tokens, key=key)
            for token in drop_tokens:
                self._tokens.drop(token)

            delta = time.perf_counter() - time0
            new_size = len(self._tokens)
            print(
                f"  [iter {iteration}] {size_hat} -> {new_size} tokens  ({delta:.2f}s)"
            )

            size_hat = len(self._tokens)
            if size_hat >= size_hat0:
                break

        # Index is built once after trimming so each token has a stable integer ID
        self._build_index()

    def _build_index(self):
        """Assign consecutive non-negative integers to each token in iteration order."""
        self._index = {str(token): i for i, token in enumerate(self._tokens)}

    def __len__(self) -> int:
        """Return the number of tokens in the trained vocabulary.

        :return: Count of tokens, which may differ from the target size passed to __init__
        """
        return len(self._tokens)

    def index(self, token: str) -> int:
        """Return the integer index for a vocabulary token string.

        :param token: Token string to look up
        :return: Non-negative index when found, or UNKNOWN (-1) when not in vocabulary
        """
        return self._index.get(token, Vocabulary.UNK)

    @property
    def tokens(self):
        """Get the learned vocabulary tokens.

        :return: Iterable of Token objects in the vocabulary
        """
        return list(self._tokens)

    def save(self, path):
        """Save the vocabulary to a single JSON file.

        :param path: File path to write the vocabulary JSON
        """
        data = {"tokens": self._tokens.save(), "forms": self._forms.save()}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Vocabulary":
        """Load a vocabulary from a previously saved JSON file.

        :param path: File path to read the vocabulary JSON
        :return: Reconstructed Vocabulary object with saved tokens and forms
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = object.__new__(cls)
        vocab._tokens = Tokens.load(data["tokens"])
        vocab._forms = Forms.load(data["forms"], vocab._tokens)
        vocab._build_index()
        return vocab

    def tokenize(self, text: str, unk: int) -> list[int]:
        """Split text into the best subword token sequence as integer IDs.

        :param text: Raw text string to tokenize
        :param unk: Integer ID to use for tokens not found in the vocabulary
        :return: List of integer token IDs covering the full text
        """
        token_ids = []
        for form_str in clean_text(text).split():
            form = self._forms.get(form_str)
            if form is None:
                form = self._forms.register(form_str)
            elif form.tokenization is None:
                form.tokenize()
            for token_str in form.tokenization:
                token_ids.append(self._index.get(token_str, unk))
        return token_ids
