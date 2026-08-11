__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch import Tensor
from torch.nn import Module

from model.tokenizer import Tokenizer
from tokens.forms import Forms
from tokens.tokens import Tokens
from tokens.vocabulary import Vocabulary


class Model(Module):
    """Encoder-only transformer that predicts masked tokens from context."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        dim_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        """Initialize the masked language model.

        :param tokenizer: Tokenizer whose sentinel IDs govern embedding layout
        :param dim_model: Dimensionality of token and positional embeddings
        :param num_heads: Number of attention heads per encoder layer
        :param num_layers: Number of stacked transformer encoder layers
        :param max_len: Maximum sequence length for positional embeddings
        :param dropout: Dropout probability for embeddings and sublayers
        """
        super().__init__()
        self._tokenizer = tokenizer
        self._vocab_size = tokenizer.size
        self._dim_model = dim_model
        self._num_heads = num_heads
        self._num_layers = num_layers
        self._max_len = max_len
        self._dropout = dropout

        # Embedding tables cover vocabulary and special tokens
        special_size = -min(tokenizer.SPECIAL_TOKENS.values())
        padding_idx = self._vocab_size - tokenizer.padding - 1
        self._token_embedding = nn.Embedding(
            self._vocab_size + special_size, dim_model, padding_idx=padding_idx
        )
        self._position_embedding = nn.Embedding(max_len, dim_model)
        self._embedding_norm = nn.LayerNorm(dim_model)
        self._embedding_dropout = nn.Dropout(dropout)

        # Encoder model stacks encoder layers with residual connections and normalization
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=num_heads,
            dim_feedforward=4 * dim_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self._encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(dim_model),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        """Encode token IDs and project hidden states to vocabulary logits.

        :param tokens: Integer tensor of shape (batch, seq_len)
        :return: Logit tensor of shape (batch, seq_len, vocab_size)
        """
        positions = torch.arange(tokens.size(1)).unsqueeze(0)
        positions = positions.to(tokens.device)

        # Map negative special tokens to their embedding table slots
        indices = torch.where(tokens >= 0, tokens, self._vocab_size - tokens - 1)
        x = self._token_embedding(indices) + self._position_embedding(positions)
        x = self._embedding_dropout(self._embedding_norm(x))
        padding_mask = tokens == self._tokenizer.padding
        x = self._encoder(x, src_key_padding_mask=padding_mask)

        # Weight-tied projection: reuse the vocab portion of the embedding matrix
        return functional.linear(x, self._token_embedding.weight[: self._vocab_size])

    def embeddings(self) -> Tensor:
        """Extract the learned token embedding matrix.

        :return: Detached weight tensor of shape (vocab_size, dim_model)
        """
        return self._token_embedding.weight[: self._vocab_size].detach().clone()

    def save(self, path) -> None:
        """Save model weights, hyperparameters, and vocabulary to a checkpoint file.

        :param path: File path to write the checkpoint
        """
        vocab = self._tokenizer._vocabulary
        checkpoint = {
            "config": {
                "dim_model": self._dim_model,
                "num_heads": self._num_heads,
                "num_layers": self._num_layers,
                "max_len": self._max_len,
                "dropout": self._dropout,
            },
            "state_dict": self.state_dict(),
            "vocabulary": {
                "tokens": vocab._tokens.save(),
                "forms": vocab._forms.save(),
            },
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path) -> "Model":
        """Load a model from a previously saved checkpoint file.

        :param path: File path to read the checkpoint from
        :return: Reconstructed Model with saved weights and vocabulary
        """
        checkpoint = torch.load(path, weights_only=False)
        tokens = Tokens.load(checkpoint["vocabulary"]["tokens"])
        forms = Forms.load(checkpoint["vocabulary"]["forms"], tokens)
        # Bypass __init__ to reconstruct vocabulary without re-reading raw notes
        vocabulary = object.__new__(Vocabulary)
        vocabulary._tokens = tokens
        vocabulary._forms = forms
        vocabulary._build_index()
        tokenizer = Tokenizer(vocabulary)
        model = cls(tokenizer=tokenizer, **checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model
