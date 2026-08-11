__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import math

from tokens.tokens import Tokens


class Form:
    """Word form with different token segmentations."""

    def __init__(
        self, text: str, tokens: Tokens, init_tokens: bool = True, max_len: int = 16
    ):
        """Initialize a word form with all different token segmentations.

        :param text: String representing the word piece
        :param tokens: Tokens registry used for tokenization and lookup
        :param init_tokens: Whether to initialize unseen substrings as new tokens, default True
        :param max_len: Maximum length of any generated substring token, default 16
        """
        self._text = text
        self._count = 1
        self._tokens = tokens
        self._counts = {}

        self._alpha = {0: 0.0}
        self._beta = {len(text): 0.0}
        self._tokenization = None
        if init_tokens:
            self._init_tokens(max_len)

    def _init_tokens(self, max_len: int):
        """Initialize all substrings of the form up to max_len as tokens in the registry.

        :param max_len: Maximum length of any generated substring token
        """
        n = len(self._text)
        for i in range(0, n):
            j_max = min(i + max_len, n)
            for j in range(i + 1, j_max + 1):
                token_str = self._text[i:j]
                self._counts[token_str] = self._counts.get(token_str, 0) + 1

        for token_str, count in self._counts.items():
            if token_str not in self._tokens:
                self._tokens.initialize(token_str, count)
            else:
                self._tokens.increment(token_str, count)

    def increment(self):
        """Increment the count of the form and all its tokens."""
        self._count += 1
        for token_str, count in self._counts.items():
            self._tokens.increment(token_str, count)

    def probabilize(self):
        """Run the forward-backward passes to compute segmentation probabilities."""
        self._calc_forward_pass()
        self._calc_backward_pass()

    def expect(self):
        """Add expected token counts from this form's segmentation distribution."""
        self._add_expected_counts()

    def _calc_forward_pass(self):
        """Calculate the alpha probabilities of the form masses in forward pass.

        # a(0) = 0.0 by definition
        # a(i) = log sum_{j=0}^{j < i} exp(a(j) + log p(token_{j:i}))
        """
        n = len(self._text)
        self._alpha = {0: 0.0}
        for i in range(1, n + 1):
            j_min = max(0, i - self._tokens.max_len)
            log_probas = []
            for j in range(j_min, i):
                token_string = self._text[j:i]
                token = self._tokens.get(token_string)
                if token is None:
                    continue
                log_probas.append(self._alpha[j] + token.log_proba)
            max_log_proba = max(log_probas)
            exp_hats = [math.exp(log_proba - max_log_proba) for log_proba in log_probas]
            exp_alpha_i = max_log_proba + math.log(sum(exp_hats))
            self._alpha[i] = exp_alpha_i

    def _calc_backward_pass(self):
        """Calculate the beta probabilities of the form masses in backward pass.

        # b(len(text)) = 0.0 by definition
        # b(i) = log sum_{j = i}^{j < n} exp(b(j) + log p(token_{i:j}))
        """
        n = len(self._text)
        self._beta = {n: 0.0}
        for i in range(n - 1, -1, -1):
            j_max = min(i + self._tokens.max_len, n)
            log_probas = []
            for j in range(i + 1, j_max + 1):
                token_string = self._text[i:j]
                token = self._tokens.get(token_string)
                if token is None:
                    continue
                log_probas.append(self._beta[j] + token.log_proba)
            max_log_proba = max(log_probas)
            exp_hats = [math.exp(log_proba - max_log_proba) for log_proba in log_probas]
            exp_beta_i = max_log_proba + math.log(sum(exp_hats))
            self._beta[i] = exp_beta_i

    def _add_expected_counts(self):
        """Add the expected token count for all form tokens.

        # E(token) += count * exp(a(i) + log p(token_{i:j}) + b(j) - a(n))
        """
        alpha_n = self._alpha[len(self._text)]
        # No token path reaches the end of this form, so it contributes nothing to any expected count
        if alpha_n == float("-inf"):
            return
        n = len(self._text)
        for i in range(0, n):
            j_max = min(i + self._tokens.max_len, n)
            for j in range(i + 1, j_max + 1):
                token_string = self._text[i:j]
                token = self._tokens.get(token_string)
                if token is None:
                    continue
                cond_proba = math.exp(
                    self._alpha[i] + token.log_proba + self._beta[j] - alpha_n
                )
                token.expect(cond_proba, self._count)

    def tokenize(self):
        """Find and store the Viterbi best tokenization of this form."""
        n = len(self._text)
        viterbi = {0: 0.0}
        back = {}
        for i in range(1, n + 1):
            j_min = max(0, i - self._tokens.max_len)
            for j in range(j_min, i):
                token_str = self._text[j:i]
                token = self._tokens.get(token_str)
                if token is None:
                    continue
                score = viterbi[j] + token.log_proba
                if i not in viterbi or score > viterbi[i]:
                    viterbi[i] = score
                    back[i] = j
        tokenization = []
        i = n
        while i > 0 and i in back:
            j = back[i]
            tokenization.append(self._text[j:i])
            i = j
        tokenization.reverse()
        self._tokenization = tokenization

    @property
    def tokenization(self):
        """Get the Viterbi best tokenization of this form.

        :return: List of token strings, or None if tokenize has not been called
        """
        return self._tokenization

    def save(self) -> dict:
        """Serialize this form to a plain dict.

        :return: Dict with text, count, counts, and tokenization
        """
        return {
            "text": self._text,
            "count": self._count,
            "counts": self._counts,
            "tokenization": self._tokenization,
        }

    @classmethod
    def load(cls, data: dict, tokens: Tokens) -> "Form":
        """Reconstruct a Form object from a plain dict.

        :param data: Dict previously produced by save
        :param tokens: Tokens registry this form belongs to
        :return: Reconstructed Form object with saved statistics
        """
        form = object.__new__(cls)
        form._text = data["text"]
        form._count = data["count"]
        form._tokens = tokens
        form._counts = data["counts"]
        form._tokenization = data.get("tokenization")
        form._alpha = {0: 0.0}
        form._beta = {len(data["text"]): 0.0}
        return form
