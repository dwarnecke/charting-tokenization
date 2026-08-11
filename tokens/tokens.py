__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

from tokens.token import Token


class Tokens:
    """Set of tokens available for segmentation."""

    def __init__(self, max_len: int = 16):
        """Initialize the set of tokens available for segmentation.

        :param max_len: Maximum length of any token, default 16
        """
        self._tokens = {}
        self._total_count = 0
        self._max_len = max_len

    def initialize(self, string: str, count: int = 1):
        """Add a token to the set or increment its count if it already exists.

        :param string: String representing the token
        :param count: Number of occurrences to add, default 1
        """
        if string not in self._tokens:
            token = Token(string)
            self._tokens[string] = token
            token.increment(count)
            self._total_count += count

    def increment(self, string: str, count: int = 1):
        """Increment the count of a token.

        :param string: String representing the token
        :param count: Number of occurrences to add, default 1
        """
        token = self.get(string)
        if token is not None:
            token.increment(count)
            self._total_count += count

    def get(self, string: str) -> Token:
        """Get the Token object for a string if it exists.

        :param string: String of token to get
        :return: Token object for the string if it exists, None otherwise
        """
        return self._tokens[string] if string in self._tokens else None

    def zero(self):
        """Zero the expected counts of all tokens."""
        for token in self._tokens.values():
            token.zero()

    def probabilize(self):
        """Calculate the log-probability of each token relative to the total count."""
        for token in self._tokens.values():
            token.probabilize(self._total_count)

    def drop(self, token: Token):
        """Drop the token from the dictionary.

        :param token: Token object to drop
        """
        string = str(token)
        if string in self._tokens and not self._tokens[string].pinned:
            token_count = self._tokens[string].count
            self._total_count -= token_count
            del self._tokens[string]

    def __iter__(self):
        """Iterate over the token values in the set.

        :return: Iterator over Token objects
        """
        return iter(self._tokens.values())

    def __len__(self):
        """Get the number of tokens in the set.

        :return: Number of tokens in the set
        """
        return len(self._tokens)

    def __contains__(self, string: str) -> bool:
        """Check if a token string is in the set.

        :param string: String of the token to check
        :return: True if the token string is in the set, False otherwise
        """
        return string in self._tokens

    @property
    def total_count(self) -> int:
        """Get the total count across all tokens.

        :return: Sum of all token counts
        """
        return self._total_count

    @property
    def unpinned_tokens(self) -> list:
        """Get the tokens that are not pinned to the vocabulary.

        :return: List of unpinned Token objects
        """
        return [token for token in self._tokens.values() if not token.pinned]

    @property
    def max_len(self) -> int:
        """Get the configured maximum token length.

        :return: Maximum length any token in the set is allowed to have
        """
        return self._max_len

    def save(self) -> dict:
        """Serialize the token set to a plain dict.

        :return: Dict with total_count, max_len, and a list of token records
        """
        return {
            "total_count": self._total_count,
            "max_len": self._max_len,
            "tokens": [token.save() for token in self._tokens.values()],
        }

    @classmethod
    def load(cls, data: dict) -> "Tokens":
        """Reconstruct a Tokens object from a plain dict.

        :param data: Dict previously produced by save
        :return: Reconstructed Tokens object with saved statistics
        """
        tokens = cls(max_len=data.get("max_len", 16))
        tokens._total_count = data["total_count"]
        for token_dict in data["tokens"]:
            token = Token.load(token_dict)
            tokens._tokens[token_dict["token"]] = token
        tokens.probabilize()
        return tokens
