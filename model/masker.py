__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import torch
from torch import device

from model.tokenizer import Tokenizer


class Masker:
    """Applies single-token BERT masking to batches of token-ID sequences."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        device: device,
        mask_proba: float = 0.8,
        random_proba: float = 0.1,
    ):
        """Initialize the masker with the tokenizer and corruption probabilities.

        :param tokenizer: Tokenizer whose masking sentinel ID is substituted in
        :param device: Device the returned tensors are allocated on
        :param mask_proba: Fraction of selected tokens to mask, default 0.8
        :param random_proba: Fraction of selected tokens to randomize, default 0.1
        """
        self._tokenizer = tokenizer
        self._vocab_size = tokenizer.size
        self._device = device
        self._mask_proba = mask_proba
        self._random_proba = random_proba

    def mask(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply single-token BERT masking to every sequence in a batch.

        :param tokens: Clean token-ID tensor of shape (batch, seq_len)
        :return: Tuple of (corrupted inputs, labels with -100 at unselected positions)
        """
        batch_size = tokens.size(0)
        batch_idxs = torch.arange(batch_size, device=self._device)

        # Select one random non-special token for each sequence to mask
        eligible = tokens >= 0
        rand_tensor = torch.rand_like(tokens.float())
        rand_weights = rand_tensor.masked_fill(~eligible, float("-inf"))
        positions = rand_weights.argmax(dim=1)
        eligible_seqs = eligible.any(dim=1)

        # Label only the one selected position as the target token
        labels = torch.full_like(tokens, -100)
        batch_rows = batch_idxs[eligible_seqs]
        labels[batch_rows, positions[eligible_seqs]] = tokens[
            batch_rows, positions[eligible_seqs]
        ]

        # Mask the parameterized proportion of the selected tokens
        masked = tokens.clone()
        alpha1 = torch.rand(batch_size, device=self._device)
        replace_mask = eligible_seqs & (alpha1 < self._mask_proba)
        masked[batch_idxs[replace_mask], positions[replace_mask]] = (
            self._tokenizer.masking
        )

        # Randomize the parameterized proportion of the selected tokens
        beta = self._random_proba / (1 - self._mask_proba)
        alpha2 = torch.rand(batch_size, device=self._device)
        replace_random = eligible_seqs & ~replace_mask & (alpha2 < beta)
        num_random = int(replace_random.sum())
        if num_random > 0:
            random_tokens = torch.randint(
                0, self._vocab_size, (num_random,), device=self._device
            )
            masked[batch_idxs[replace_random], positions[replace_random]] = (
                random_tokens
            )

        return masked, labels
