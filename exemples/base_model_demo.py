import torch
import torch.nn as nn

from pulse.core.base_model import BaseModel


class LinearHeadModel(BaseModel):
    """Minimal concrete subclass of BaseModel for demonstration."""

    def __init__(self, input_size: int, output_size: int):
        super().__init__(input_size=input_size, output_size=output_size)
        self.linear = nn.Linear(input_size, output_size)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout(x))


def main() -> None:
    torch.manual_seed(42)

    model = LinearHeadModel(input_size=6, output_size=2)
    print(f"Trainable parameters (all active): {model.count_parameters()}")

    # Freeze weights to verify count_parameters() only counts trainable parameters
    model.linear.weight.requires_grad = False
    print(f"Trainable parameters (weight frozen): {model.count_parameters()}")
    model.linear.weight.requires_grad = True

    # Put model in training mode intentionally before calling predict()
    model.train(True)
    x = torch.randn(4, 6)

    out_a = model.predict(x)
    out_b = model.predict(x)

    # Because predict() switches to eval() and disables dropout during inference,
    # repeated calls on the same input produce identical outputs and restore train(True).
    print(f"Output shape: {out_a.shape}")
    print(f"Requires grad during predict(): {out_a.requires_grad}")
    print(f"Deterministic predictions with dropout: {torch.equal(out_a, out_b)}")
    print(f"Model training mode restored after predict(): {model.training}")


if __name__ == "__main__":
    main()
