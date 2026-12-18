from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pulse.core.base_model import BaseModel


class Trainer:
    """Training and evaluation loop manager for PyTorch models."""

    def __init__(
        self,
        model: BaseModel,
        optimizer: torch.optim.Optimizer,
        loss_function: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 10,
        device: torch.device | str = "cpu",
    ):
        self.device = self._validate_device(device)

        if not isinstance(model, BaseModel):
            raise TypeError("model must be a BaseModel instance")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch optimizer")
        if not isinstance(loss_function, nn.Module):
            raise TypeError("loss_function must be a PyTorch module (nn.Module)")
        if not isinstance(train_loader, DataLoader):
            raise TypeError("train_loader must be a PyTorch DataLoader")
        if val_loader is not None and not isinstance(val_loader, DataLoader):
            raise TypeError("val_loader must be None or a PyTorch DataLoader")
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError("epochs must be an int")
        if epochs <= 0:
            raise ValueError("epochs must be strictly positive")

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_function = loss_function.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.epochs = epochs

    def _prepare_batch(self, batch: tuple | list):
        """Validate a (inputs, targets) batch and move tensors to target device."""
        if not isinstance(batch, (tuple, list)):
            raise TypeError("batch must be a tuple or a list")
        if len(batch) != 2:
            raise ValueError("batch must contain two elements")

        inputs, targets = batch

        if not isinstance(inputs, torch.Tensor):
            raise TypeError("input must be a PyTorch tensor")
        if not isinstance(targets, torch.Tensor):
            raise TypeError("target must be a PyTorch tensor")

        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        return inputs, targets

    def _train_epoch(self) -> float:
        """Train for one epoch and return mean batch loss."""
        if not self.model.training:
            self.model.train()

        total_loss: float = 0.0

        for batch in self.train_loader:
            inputs, targets = self._prepare_batch(batch=batch)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_function(outputs, targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        if len(self.train_loader) == 0:
            return 0.0
        else:
            return total_loss / len(self.train_loader)

    def fit(self) -> list[float]:
        """Run training for all configured epochs and return loss history."""
        history = []
        for _ in range(self.epochs):
            train_loss = self._train_epoch()
            history.append(train_loss)

        return history

    def evaluate(self) -> float:
        """Compute average loss on val_loader without tracking gradients."""
        if self.val_loader is None:
            raise ValueError("val_loader must not be None")

        prev_mode = self.model.training
        self.model.eval()

        try:
            total_loss = 0.0
            with torch.no_grad():
                for batch in self.val_loader:
                    inputs, targets = self._prepare_batch(batch=batch)
                    outputs = self.model(inputs)
                    loss = self.loss_function(outputs, targets)
                    total_loss += loss.item()
        finally:
            self.model.train(prev_mode)  # Restore original train/eval mode

        if len(self.val_loader) == 0:
            return 0.0
        else:
            return total_loss / len(self.val_loader)

    def save_model(self, path: str | Path) -> None:
        """Save model weights to disk, creating parent directories if needed."""
        if isinstance(path, (str, Path)):
            path = Path(path)
        else:
            raise TypeError("path must be a Path or a str")

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: str | Path) -> None:
        """Load model weights from disk onto the configured device."""
        if isinstance(path, (str, Path)):
            path = Path(path)

        if not path.is_file():
            raise FileNotFoundError("File does not exist")

        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict=state_dict)

    def save_checkpoint(self, path: str | Path, epoch: int = 0) -> None:
        """Save epoch, model weights, and optimizer state to a checkpoint file."""
        if not isinstance(path, (str, Path)):
            raise TypeError("Specified path is not a str or Path")
        path = Path(path)
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an int")
        if epoch < 0:
            raise ValueError("epoch must be greater than or equal to 0")

        parent_dir = path.parent
        if not parent_dir.is_dir():
            parent_dir.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.touch(exist_ok=True)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore model and optimizer states from a checkpoint and return saved epoch."""
        if not isinstance(path, (str, Path)):
            raise TypeError("path must be of type str or pathlib.Path")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError("File does not exist")

        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint.get("epoch", 0)

    @staticmethod
    def _validate_device(device: torch.device | str) -> torch.device:
        """Validate device syntax and CUDA availability, returning a torch.device."""
        if not isinstance(device, (torch.device, str)):
            raise TypeError("device must be a str or a torch.device")

        # 1. Syntax validation
        try:
            parsed_device = torch.device(device)
        except RuntimeError as e:
            raise ValueError(f"Invalid device specification: '{device}'") from e

        # 2. Hardware validation (CUDA)
        if parsed_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"Device '{parsed_device}' is valid, but CUDA is not available."
                )
            if (
                parsed_device.index is not None
                and parsed_device.index >= torch.cuda.device_count()
            ):
                raise RuntimeError(
                    f"Device '{parsed_device}' is unavailable (only"
                    f" {torch.cuda.device_count()} GPU(s) detected)."
                )

        return parsed_device