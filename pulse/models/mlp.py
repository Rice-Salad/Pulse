from itertools import pairwise
import torch.nn as nn

from pulse.core.base_model import BaseModel


class MLP(BaseModel):
    """Multi-layer perceptron with ReLU activations on hidden layers."""

    def __init__(self, input_size: int, output_size: int, hidden_layers: list = []):
        super().__init__(input_size, output_size)

        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = list(hidden_layers)  # Copy to avoid mutating caller list

        self.activation = nn.ReLU()
        self.layers = self._build_layers()

    def _build_layers(self) -> nn.ModuleList:
        """Build consecutive linear layers from input to output size."""
        layer_sizes = [self.input_size, *self.hidden_layers, self.output_size]
        return nn.ModuleList(
            nn.Linear(in_features=in_features, out_features=out_features)
            for in_features, out_features in pairwise(layer_sizes)
        )

    def forward(self, x):
        """Run forward pass; keep final output raw (no activation)."""
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)