import torch.nn as nn
import torch
from abc import ABC, abstractmethod

class BaseModel(nn.Module, ABC):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    @abstractmethod
    def forward(self, x):
        pass

    def predict(self, x):
        prev_mode = self.training
        self.eval()
        try:
            with torch.no_grad():
                result = self(x)
        finally:
            self.train(prev_mode)
        return result

    def count_parameters(self):
        total = 0
        for param in self.parameters():
            if param.requires_grad:
                total+=param.numel()
        return total