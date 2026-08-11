__author__ = "Dylan Warnecke"
__email__ = "dylan.warnecke@gmail.com"

import torch
import torch.nn as nn
from torch import device
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from model.masker import Masker
from model.model import Model
from model.tokenizer import Tokenizer


class Trainer:
    """Trains a masked language model and extracts token embeddings."""

    def __init__(
        self,
        model: Model,
        tokenizer: Tokenizer,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        optimizer: Optimizer,
        device: device,
    ):
        """Initialize the trainer with model, data loaders, optimizer, and device.

        :param model: Masked language model to train
        :param tokenizer: Tokenizer whose sentinel IDs are used during masking
        :param train_loader: DataLoader for training data batches
        :param eval_loader: DataLoader for evaluation data batches
        :param optimizer: Optimizer for model training
        :param device: Device to run training on
        """
        self._model = model.to(device)
        self._tokenizer = tokenizer
        self._train_loader = train_loader
        self._eval_loader = eval_loader
        self._optimizer = optimizer
        self._device = device
        self._vocab_size = tokenizer.size
        self._masker = Masker(tokenizer, device)
        self._loss = nn.CrossEntropyLoss(ignore_index=-100)

    def _train_epoch(self) -> float:
        """Run one training pass over the training data.

        :return: Mean training loss for the epoch
        """
        self._model.train()
        total_loss = 0.0

        # Train over many batches to update multiple times per epoch
        for batch in self._train_loader:
            batch = batch.to(self._device)
            inputs, labels = self._masker.mask(batch)
            logits = self._model(inputs)
            loss = self._loss(logits.view(-1, self._vocab_size), labels.view(-1))
            self._optimizer.zero_grad()
            loss.backward()
            self._optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self._train_loader)

    def _eval_epoch(self) -> float:
        """Evaluate one pass over the evaluation set.

        :return: Mean evaluation loss
        """
        self._model.eval()
        total_loss = 0.0

        # Evaluate without gradient tracking to save computation
        with torch.no_grad():
            for batch in self._eval_loader:
                batch = batch.to(self._device)
                inputs, labels = self._masker.mask(batch)
                logits = self._model(inputs)
                loss = self._loss(logits.view(-1, self._vocab_size), labels.view(-1))
                total_loss += loss.item()
        return total_loss / len(self._eval_loader)

    def train(self, num_epochs: int) -> tuple[dict, dict]:
        """Train the model for a fixed number of epochs.

        :param num_epochs: Number of full passes over the training data
        :return: Tuple of loss history and trained model state dict
        """
        losses = {"train": [], "eval": []}

        print(f"\nTraining for {num_epochs} epochs on device {self._device}...")
        for epoch in range(1, num_epochs + 1):
            report = f"Epoch {epoch}/{num_epochs}"

            train_loss = self._train_epoch()
            losses["train"].append(train_loss)
            report += f", train loss {train_loss:.4f}"

            eval_loss = self._eval_epoch()
            losses["eval"].append(eval_loss)
            report += f", eval loss {eval_loss:.4f}"

            print(report)

        # Save the trained model state with the training losses
        model_state = self._model.state_dict()
        return losses, model_state

    def embeddings(self) -> torch.Tensor:
        """Detach and return the learned embedding matrix from the model.

        :return: Embedding weight tensor of shape (vocab_size, dim_model)
        """
        return self._model.embeddings()
