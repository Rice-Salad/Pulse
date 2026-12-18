import torch

from pulse.models.mlp import MLP


def main() -> None:
    torch.manual_seed(42)

    model = MLP(
        input_size=8,
        output_size=3,
        hidden_layers=[32, 16],
    )

    x = torch.randn(5, 8)
    logits = model.predict(x)

    print(model)
    print(f"Total trainable parameters: {model.count_parameters()}")
    print(f"Input shape:  {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Predicted classes: {logits.argmax(dim=-1).tolist()}")


if __name__ == "__main__":
    main()
