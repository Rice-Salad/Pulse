from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """Abstract base class for PyTorch models with fixed input and output sizes."""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    @abstractmethod
    def forward(self, x):
        """Define forward pass in subclasses."""
        pass

    def predict(self, x):
        """Run inference without gradients and restore prior training mode."""
        prev_mode = self.training
        self.eval()
        try:
            with torch.no_grad():
                result = self(x)
        finally:
            self.train(prev_mode)
        return result

    def count_parameters(self):
        """Count total number of trainable parameters."""
        total = 0
        for param in self.parameters():
            if param.requires_grad:
                total += param.numel()
        return total