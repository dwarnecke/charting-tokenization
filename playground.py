__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import random
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from model.dataset import AdmissionDataset
from model.model import Model
from model.tokenizer import Tokenizer
from model.trainer import Trainer
from tables.note_events import NoteEvents
from tokens.vocabulary import Vocabulary

DATA_PATH = Path("data/NOTEEVENTS.csv")
VOCAB_PATH = Path("vocabulary.json")

ROWS = 5_000
EVAL_FRAC = 0.10
SEQ_LEN = 256
BATCH_SIZE = 8
DIM_MODEL = 128
NUM_HEADS = 4
NUM_LAYERS = 2
LEARNING_RATE = 1e-4
NUM_EPOCHS = 1
SEED = 0


class _AdmissionSubset:
    """Lightweight admission_notes holder so AdmissionDataset can consume a pre-split dict."""

    def __init__(self, admission_notes: dict):
        """Store a pre-split mapping of admission ID to note texts.

        :param admission_notes: Mapping of HADM_ID to list of note texts
        """
        self.admission_notes = admission_notes


if __name__ == "__main__":
    random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    vocab = Vocabulary.load(VOCAB_PATH)
    print(f"Loaded vocabulary ({len(vocab)} tokens) in {time.perf_counter()-t0:.1f}s")
    tokenizer = Tokenizer(vocab)

    t0 = time.perf_counter()
    notes = NoteEvents(DATA_PATH, rows=ROWS)
    print(f"Loaded {len(notes.data):,} notes in {time.perf_counter()-t0:.1f}s")

    # Split whole admissions, not individual notes, so no admission leaks across train/eval
    admission_notes = notes.admission_notes
    hadm_ids = list(admission_notes.keys())
    random.shuffle(hadm_ids)
    num_eval = max(1, int(len(hadm_ids) * EVAL_FRAC))
    eval_ids, train_ids = hadm_ids[:num_eval], hadm_ids[num_eval:]
    train_notes = _AdmissionSubset(
        {hadm_id: admission_notes[hadm_id] for hadm_id in train_ids}
    )
    eval_notes = _AdmissionSubset(
        {hadm_id: admission_notes[hadm_id] for hadm_id in eval_ids}
    )
    print(f"Split {len(train_ids)} train / {len(eval_ids)} eval admissions")

    t0 = time.perf_counter()
    train_dataset = AdmissionDataset(train_notes, tokenizer, max_len=SEQ_LEN)
    eval_dataset = AdmissionDataset(eval_notes, tokenizer, max_len=SEQ_LEN)
    print(f"Tokenized admissions in {time.perf_counter()-t0:.1f}s")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=train_dataset.collate,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=eval_dataset.collate,
    )

    model = Model(
        tokenizer,
        dim_model=DIM_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_len=SEQ_LEN,
    )
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    trainer = Trainer(model, tokenizer, train_loader, eval_loader, optimizer, device)

    losses, _ = trainer.train(NUM_EPOCHS)

    embeddings = trainer.embeddings()
    print(f"Learned embedding matrix shape: {tuple(embeddings.shape)}")
