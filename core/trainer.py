import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.base_model import BaseModel

from pathlib import Path


class Trainer:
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
            raise TypeError("model doit être un modèle BaseModel")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer doit être un optimizer PyTorch")
        if not isinstance(loss_function, nn.Module):
            raise TypeError("loss_function doit être un module PyTorch (nn.Module)")
        if not isinstance(train_loader, DataLoader):
            raise TypeError("train_loader doit être un DataLoader PyTorch")
        if val_loader is not None and not isinstance(val_loader, DataLoader):
            raise TypeError("val_loader doit être None ou un DataLoader PyTorch")
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError("epochs doit être un int")
        if epochs <= 0:
            raise ValueError("epochs doit être strictement positif")

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_function = loss_function.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.epochs = epochs

    def _prepare_batch(self, batch: tuple | list):
        if not isinstance(batch, (tuple, list)):
            raise TypeError("batch doit être une tuple ou un liste")
        if len(batch) != 2:
            raise ValueError("batch doit contenir deux valeurs")

        inpt, target = batch

        if not isinstance(inpt, torch.Tensor):
            raise TypeError("input doit être un tenseur pytorch")
        if not isinstance(target, torch.Tensor):
            raise TypeError("target doit être un tenseur pytorch")

        inpt = inpt.to(self.device)
        target = target.to(self.device)

        return inpt, target

    def _train_epoch(self) -> float:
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
        history = []
        for epoch in range(self.epochs):
            train_loss = self._train_epoch()
            history.append(train_loss)

        return history

    def evaluate(self) -> float:
        if self.val_loader is None:
            raise ValueError("val_loader ne doit pas être None")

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
            self.model.train(prev_mode)

        if len(self.val_loader) == 0:
            return 0.0
        else:
            return total_loss / len(self.val_loader)

    def save_model(self, path: str | Path) -> None:
        if isinstance(path, (str, Path)):
            path = Path(path)
        else:
            raise TypeError("le chemin doit être un Path() ou un str")

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: str | Path) -> None:
        if isinstance(path, (str, Path)):
            path = Path(path)

        if not path.is_file():
            raise FileNotFoundError("Le fichier n'existe pas")

        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict=state_dict)

    def save_checkpoint(self, path: str | Path, epoch: int = 0) -> None:
        if not isinstance(path, (str, Path)):
            raise TypeError("Le chemin spécifié n'est pas un str ou Path")
        path=Path(path)
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch n'est pas un int")
        if epoch < 0: raise ValueError("Il faut que epoch soit supérieur ou égale à 0")
        folder=path.parent
        if not folder.is_dir():
            folder.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.touch(exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load_checkpoint(self, path: str | Path) -> int:
        if not isinstance(path, (str, Path)):
            raise TypeError("Le path doit être de type str ou pathlib.Path")
        path=Path(path)
        if not path.is_file():
            raise FileNotFoundError("Le fichier n'existe pas")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint.get("epoch", 0)
        

    @staticmethod
    def _validate_device(device: torch.device | str) -> torch.device:
        if not isinstance(device, (torch.device, str)):
            raise TypeError("device doit être un str ou un torch.device")

        # 1. Validation syntaxique
        try:
            parsed_device = torch.device(device)
        except RuntimeError as e:
            raise ValueError(f"Désignation de device invalide : '{device}'") from e

        # 2. Validation matérielle (CUDA)
        if parsed_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"Le device '{parsed_device}' est valide, mais CUDA n'est pas"
                    " disponible."
                )
            if (
                parsed_device.index is not None
                and parsed_device.index >= torch.cuda.device_count()
            ):
                raise RuntimeError(
                    f"Le device '{parsed_device}' est indisponible (seulement"
                    f" {torch.cuda.device_count()} GPU détecté(s))."
                )

        return parsed_device
