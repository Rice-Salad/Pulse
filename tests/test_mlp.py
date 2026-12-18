from itertools import pairwise

import torch

from models.mlp import MLP


INPUT_SIZE = 4
OUTPUT_SIZE = 2
HIDDEN_LAYERS = [8, 8]


def test_count_parameters():
    model1 = MLP(
        input_size=INPUT_SIZE, output_size=OUTPUT_SIZE, hidden_layers=HIDDEN_LAYERS
    )
    model2 = MLP(input_size=INPUT_SIZE, output_size=OUTPUT_SIZE, hidden_layers=[])

    n_params1 = model1.count_parameters()
    n_params2 = model2.count_parameters()

    norm_n_params1 = 0
    for i, o in pairwise([INPUT_SIZE] + HIDDEN_LAYERS + [OUTPUT_SIZE]):
        norm_n_params1 += i * o + o

    norm_n_params2 = 0
    for i, o in pairwise([INPUT_SIZE] + [OUTPUT_SIZE]):
        norm_n_params2 += i * o + o

    assert (
        norm_n_params1 == n_params1
    ), f"attendu {norm_n_params1} paramètres, obtenu : {n_params1}"
    assert (
        norm_n_params2 == n_params2
    ), f"attendu {norm_n_params2} paramètres, obtenu : {n_params2}"


def test_output_dimensions():
    model1 = MLP(
        input_size=INPUT_SIZE, output_size=OUTPUT_SIZE, hidden_layers=HIDDEN_LAYERS
    )
    model2 = MLP(input_size=INPUT_SIZE, output_size=OUTPUT_SIZE, hidden_layers=[])

    batch_size = 5
    expected_shape = (batch_size, OUTPUT_SIZE)

    out1 = model1.predict(torch.randn(batch_size, INPUT_SIZE))
    out2 = model2.predict(torch.randn(batch_size, INPUT_SIZE))

    assert (
        out1.shape == expected_shape
    ), f"model1 : forme attendue {expected_shape}, obtenue : {tuple(out1.shape)}"
    assert (
        out2.shape == expected_shape
    ), f"model2 : forme attendue {expected_shape}, obtenue : {tuple(out2.shape)}"


if __name__ == "__main__":
    test_count_parameters()
    test_output_dimensions()