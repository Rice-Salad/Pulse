from itertools import pairwise
import pytest
import torch

from pulse.models.mlp import MLP

ARCHITECTURES = [
    pytest.param(4, 2, [], id="no_hidden_layers"),
    pytest.param(4, 2, [8], id="single_hidden_layer"),
    pytest.param(4, 2, [8, 8], id="two_hidden_layers"),
    pytest.param(10, 3, [16, 8, 4], id="deep_asymmetric"),
]


def _expected_linear_params(input_size: int, output_size: int, hidden_layers: list[int]) -> int:
    """Compute the number of parameters (weights + biases) across linear layers."""
    dims = [input_size, *hidden_layers, output_size]
    return sum(in_dim * out_dim + out_dim for in_dim, out_dim in pairwise(dims))


@pytest.mark.parametrize(("input_size", "output_size", "hidden_layers"), ARCHITECTURES)
def test_count_parameters(input_size: int, output_size: int, hidden_layers: list[int]) -> None:
    """Verify that count_parameters() matches the formula and model parameters."""
    model = MLP(
        input_size=input_size,
        output_size=output_size,
        hidden_layers=list(hidden_layers),  # Defensive copy to avoid accidental mutation
    )

    counted = model.count_parameters()
    expected = _expected_linear_params(input_size, output_size, hidden_layers)
    trainable_in_model = sum(p.numel() for p in model.parameters() if p.requires_grad)

    assert counted == expected, (
        f"Architecture ({input_size}, {hidden_layers}, {output_size}): "
        f"expected {expected} parameters, got {counted}"
    )
    assert counted == trainable_in_model, (
        f"Mismatch between count_parameters() ({counted}) and model.parameters() ({trainable_in_model})"
    )


@pytest.mark.parametrize("batch_size", [1, 5, 32])
@pytest.mark.parametrize(("input_size", "output_size", "hidden_layers"), ARCHITECTURES)
def test_output_dimensions_and_validity(
    batch_size: int,
    input_size: int,
    output_size: int,
    hidden_layers: list[int],
) -> None:
    """Verify shape, type, and finiteness of predict() outputs."""
    generator = torch.Generator().manual_seed(42)
    torch.manual_seed(42)

    model = MLP(
        input_size=input_size,
        output_size=output_size,
        hidden_layers=list(hidden_layers),
    )
    x = torch.randn(batch_size, input_size, generator=generator)

    output = model.predict(x)

    assert isinstance(output, torch.Tensor), f"Expected a torch.Tensor, got {type(output).__name__}"
    expected_shape = (batch_size, output_size)
    assert output.shape == expected_shape, (
        f"Expected shape {expected_shape}, got {tuple(output.shape)}"
    )
    assert torch.isfinite(output).all(), "Output contains NaN or infinite values"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])