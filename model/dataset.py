__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import torch
from torch import Tensor
from torch.utils.data import Dataset

from model.tokenizer import Tokenizer
from tables.note_events import NoteEvents


class AdmissionDataset(Dataset):
    """Dataset of per-admission concatenated note sequences."""

    def __init__(self, notes: NoteEvents, tokenizer: Tokenizer, max_len: int = 256):
        """Build one sequence per hospital admission by tokenizing and concatenating notes.

        :param notes: NoteEvents table grouped by admission
        :param tokenizer: Tokenizer used to tokenize and concatenate note texts
        :param max_len: Maximum token sequence length; longer sequences are truncated
        """
        self._tokenizer = tokenizer
        self._sequences = []

        # Each admission becomes one sequence: [CLS] note1 [SEP] note2 ... truncated to max_len
        for note_texts in notes.admission_notes.values():
            token_lists = tokenizer.tokenize(note_texts)
            sequence = tokenizer.concatenate(token_lists)
            self._sequences.append(sequence[:max_len])

    def __len__(self) -> int:
        """Return the number of admissions in the dataset.

        :return: Number of admission sequences
        """
        return len(self._sequences)

    def __getitem__(self, idx: int) -> list[int]:
        """Return the token sequence for one admission.

        :param idx: Admission index
        :return: List of token IDs for that admission
        """
        return self._sequences[idx]

    def collate(self, batch: list[list[int]]) -> Tensor:
        """Pad a batch of per-admission sequences to equal length and stack into a tensor.

        :param batch: List of token ID lists from __getitem__
        :return: Long tensor of shape (batch_size, max_seq_len)
        """
        padded = self._tokenizer.pad(batch)
        return torch.tensor(padded, dtype=torch.long)
