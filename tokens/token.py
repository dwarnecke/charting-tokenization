__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import math


class Token:
    """Subword token with self-tracked corpus statistics."""

    def __init__(self, token: str, count: int = 0, pinned: bool = False):
        """Initialize a subword token with an optional starting count.

        :param token: Literal subword string this token represents
        :param count: Initial corpus occurrence count, default zero
        :param pinned: Whether the token cannot be pruned from the vocabulary
        """
        self._token = token
        self._count = count
        self._expected_count = 0
        self._log_proba = float("-inf")

        # Unicharacter tokens are always pinned so every form is reconstructible
        self._pinned = pinned or len(token) == 1

    def increment(self, count: int = 1):
        """Increment the corpus occurrence count for this token.

        :param count: Number of occurrences to increment, default 1
        """
        self._count += count

    def probabilize(self, total_count: int):
        """Calculate the log-probability of this token based on its count.

        :param total_count: Total count of all tokens for probability calculation
        """
        if self._count > 0 and total_count > 0:
            self._log_proba = math.log(self._count) - math.log(total_count)

    def expect(self, cond_proba: float, form_count: int):
        """Add an expected count to this token from an E-step contribution.

        :param cond_proba: Conditional probability of this token at a position
        :param form_count: Corpus count of the word form containing this token
        """
        self._expected_count += cond_proba * form_count

    def zero(self):
        """Zero out the token expected counts."""
        self._expected_count = 0

    def save(self) -> dict:
        """Serialize this token to a plain dict.

        :return: Dict with token, count, and pinned keys
        """
        return {"token": self._token, "count": self._count, "pinned": self._pinned}

    @classmethod
    def load(cls, data: dict) -> "Token":
        """Reconstruct a Token from a plain dict.

        :param data: Dict with token, count, and pinned keys
        :return: Reconstructed Token with saved statistics
        """
        return cls(data["token"], count=data["count"], pinned=data["pinned"])

    def __str__(self) -> str:
        """Get the string representation of the token.

        :return: Subword string this token represents
        """
        return self._token

    @property
    def count(self) -> int:
        """Get the current corpus occurrence count.

        :return: Raw occurrence count accumulated from the training corpus
        """
        return self._count

    @property
    def log_proba(self) -> float:
        """Get the current log-probability of this token.

        :return: Logarithm of the probability based on the token count
        """
        return self._log_proba

    @property
    def pinned(self) -> bool:
        """Get whether this token is protected from pruning.

        :return: True if this token must not be removed during vocabulary pruning
        """
        return self._pinned

    @property
    def expected_count(self) -> float:
        """Get the current EM expected count for this token.

        :return: Expected count accumulated from the E-step
        """
        return self._expected_count
