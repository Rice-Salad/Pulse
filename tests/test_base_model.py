import pytest
import torch
import torch.nn as nn

from core.base_model import BaseModel

# =====================================================================
# MODÈLES FACTICES (DUMMY) POUR TESTER LA CLASSE ABSTRAITE
# =====================================================================


class IncompleteModel(BaseModel):
    """Sous-classe oubliant d'implémenter forward()."""

    pass


class DummyModel(BaseModel):
    """Sous-classe minimale valide pour tester les méthodes concrètes."""

    def __init__(self, input_size: int = 4, output_size: int = 2):
        super().__init__(input_size, output_size)
        self.linear = nn.Linear(input_size, output_size)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout(x))


# =====================================================================
# TESTS : ABC & __init__
# =====================================================================


def test_base_model_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        BaseModel(input_size=4, output_size=2)


def test_subclass_without_forward_cannot_be_instantiated():
    with pytest.raises(TypeError):
        IncompleteModel(input_size=4, output_size=2)


def test_base_model_init_sets_attributes():
    model = DummyModel(input_size=10, output_size=3)

    assert isinstance(model, nn.Module)
    assert isinstance(model, BaseModel)
    assert model.input_size == 10
    assert model.output_size == 3


# =====================================================================
# TESTS : predict
# =====================================================================


@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_predict_uses_eval_no_grad_and_restores_mode(
    monkeypatch, initial_training_mode
):
    model = DummyModel(input_size=4, output_size=2)
    model.train(initial_training_mode)

    observed_modes = []
    observed_grad_enabled = []
    original_forward = model.forward

    def spy_forward(x):
        observed_modes.append(model.training)
        observed_grad_enabled.append(torch.is_grad_enabled())
        return original_forward(x)

    monkeypatch.setattr(model, "forward", spy_forward)

    x = torch.randn(5, 4)
    output = model.predict(x)

    assert output.shape == (5, 2)
    assert not output.requires_grad
    assert observed_modes == [False]
    assert observed_grad_enabled == [False]
    # L'état d'origine (train ou eval) est bien restauré
    assert model.training is initial_training_mode


def test_predict_is_deterministic_with_dropout():
    model = DummyModel(input_size=4, output_size=2)
    model.train(True)  # Dropout actif normalement en mode train()

    x = torch.randn(8, 4)
    out1 = model.predict(x)
    out2 = model.predict(x)

    # Si eval() est bien activé dans predict(), le Dropout est désactivé -> sorties identiques
    assert torch.equal(out1, out2)
    assert model.training is True


def test_predict_restores_mode_even_on_exception(monkeypatch):
    model = DummyModel(input_size=4, output_size=2)
    model.train(True)

    def broken_forward(x):
        raise RuntimeError("Crash simulé dans forward")

    monkeypatch.setattr(model, "forward", broken_forward)

    with pytest.raises(RuntimeError, match="Crash simulé"):
        model.predict(torch.randn(2, 4))

    # Le bloc finally doit avoir restauré le mode train()
    assert model.training is True


# =====================================================================
# TESTS : count_parameters
# =====================================================================


def test_count_parameters_all_trainable():
    # nn.Linear(4, 2) : (4 * 2) poids + 2 biais = 10 paramètres
    model = DummyModel(input_size=4, output_size=2)

    assert model.count_parameters() == 10


def test_count_parameters_ignores_frozen_parameters():
    model = DummyModel(input_size=4, output_size=2)

    # On gèle les poids (8 params) et on ne laisse que les biais entraînables (2 params)
    model.linear.weight.requires_grad = False

    assert model.count_parameters() == 2


def test_count_parameters_when_all_frozen():
    model = DummyModel(input_size=4, output_size=2)
    for param in model.parameters():
        param.requires_grad = False

    assert model.count_parameters() == 0
