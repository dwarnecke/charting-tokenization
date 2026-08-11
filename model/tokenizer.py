__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

from tokens.vocabulary import Vocabulary


class Tokenizer:
    """Tokenizer for converting text into token IDs based on a vocabulary."""

    # Reserved sentinel indices for special tokens outside the learned vocabulary
    SPECIAL_TOKENS = {
        "padding": -1,
        "unknown": -2,
        "classification": -3,
        "separator": -4,
        "masking": -5,
    }

    def __init__(self, vocabulary: Vocabulary):
        """Initialize the tokenizer with a vocabulary.

        :param vocabulary: Vocabulary object containing the tokens and forms
        """
        self._vocabulary = vocabulary

    @property
    def size(self) -> int:
        """Get the number of tokens in the trained vocabulary.

        :return: Count of tokens, not including reserved special sentinel IDs
        """
        return len(self._vocabulary)

    @property
    def padding(self) -> int:
        """Get the padding sentinel token ID.

        :return: Integer ID appended to pad sequences to equal length
        """
        return self.SPECIAL_TOKENS["padding"]

    @property
    def masking(self) -> int:
        """Get the mask sentinel token ID.

        :return: Integer ID substituted for tokens selected during masked training
        """
        return self.SPECIAL_TOKENS["masking"]

    @property
    def classification(self) -> int:
        """Get the classification sentinel token ID.

        :return: Integer ID prepended to every input sequence
        """
        return self.SPECIAL_TOKENS["classification"]

    @property
    def separator(self) -> int:
        """Get the separator sentinel token ID.

        :return: Integer ID inserted between concatenated sequence segments
        """
        return self.SPECIAL_TOKENS["separator"]

    @property
    def unknown(self) -> int:
        """Get the unknown sentinel token ID.

        :return: Integer ID used when a subword is absent from the vocabulary
        """
        return self.SPECIAL_TOKENS["unknown"]

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        """Tokenize a list of strings into a list of token lists.

        :param texts: List of strings to tokenize
        :return: List of lists of token IDs, padded to the same length
        """
        tokenized_texts = []
        for text in texts:
            text = text.lower()
            tokens = self._vocabulary.tokenize(text, unk=self.unknown)
            tokenized_texts.append(tokens)
        return tokenized_texts

    def concatenate(self, token_lists: list[list[int]]) -> list[int]:
        """Concatenate a list of token lists into a single list of token IDs.

        :param token_lists: List of lists of token IDs
        :return: Single list of concatenated token IDs
        """
        concatenated_tokens = [self.classification] + token_lists[0]
        for tokens in token_lists[1:]:
            concatenated_tokens.extend([self.separator])
            concatenated_tokens.extend(tokens)
        return concatenated_tokens

    def pad(self, token_lists: list[list[int]]):
        """Pad a list of token lists to the same length.

        :param token_lists: List of lists of token IDs to pad
        :return: List of lists of token IDs, padded to the same length
        """
        max_length = max(len(tokens) for tokens in token_lists)
        padded_token_lists = []
        for tokens in token_lists:
            padding_length = max_length - len(tokens)
            padded_token_lists.append(tokens + [self.padding] * padding_length)
        return padded_token_lists
