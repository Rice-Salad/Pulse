import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from core.trainer import Trainer
from models.mlp import MLP

# =====================================================================
# FIXTURES
# =====================================================================


@pytest.fixture
def valid_components():
    input_size = 4
    output_size = 2
    model = MLP(input_size=input_size, output_size=output_size, hidden_layers=[8])
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()

    x = torch.randn(20, input_size)
    y = torch.randint(0, output_size, (20,))
    dataset = TensorDataset(x, y)
    train_loader = DataLoader(dataset, batch_size=4)
    val_loader = DataLoader(dataset, batch_size=4)

    return {
        "model": model,
        "optimizer": optimizer,
        "loss_function": loss_function,
        "train_loader": train_loader,
        "val_loader": val_loader,
    }


@pytest.fixture
def trainer(valid_components):
    return Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=valid_components["val_loader"],
        epochs=5,
        device="cpu",
    )


# =====================================================================
# TESTS : __init__
# =====================================================================


def test_trainer_init_valid(valid_components):
    trainer = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=None,
        epochs=10,
        device="cpu",
    )

    assert trainer.device == torch.device("cpu")
    assert trainer.val_loader is None
    assert trainer.epochs == 10
    assert next(trainer.model.parameters()).device == torch.device("cpu")


@pytest.mark.parametrize(
    ("override_key", "bad_value", "expected_msg"),
    [
        ("model", nn.Linear(4, 2), "BaseModel"),  # nn.Module mais pas BaseModel
        ("optimizer", "adam", "optimizer PyTorch"),
        ("loss_function", lambda x, y: x - y, "nn.Module"),
        ("train_loader", [(1, 2)], "train_loader doit être un DataLoader"),
        ("val_loader", [(1, 2)], "val_loader doit être None ou un DataLoader"),
        ("epochs", 10.5, "epochs doit être un int"),
        ("epochs", True, "epochs doit être un int"),  # Piège bool sous-classe de int
    ],
)
def test_trainer_init_type_errors(
    valid_components, override_key, bad_value, expected_msg
):
    kwargs = {**valid_components, override_key: bad_value}
    with pytest.raises(TypeError, match=expected_msg):
        Trainer(**kwargs)


@pytest.mark.parametrize("invalid_epochs", [0, -1, -100])
def test_trainer_init_invalid_epochs_value(valid_components, invalid_epochs):
    with pytest.raises(ValueError, match="strictement positif"):
        Trainer(**valid_components, epochs=invalid_epochs)


# =====================================================================
# TESTS : _prepare_batch
# =====================================================================


@pytest.mark.parametrize(
    "batch",
    [
        (torch.tensor([1.0, 2.0]), torch.tensor([0, 1])),
        [torch.tensor([1.0, 2.0]), torch.tensor([0, 1])],
    ],
)
def test_prepare_batch_valid(trainer, batch):
    inpt, target = trainer._prepare_batch(batch)

    assert isinstance(inpt, torch.Tensor)
    assert isinstance(target, torch.Tensor)
    assert inpt.device == trainer.device
    assert target.device == trainer.device
    assert torch.equal(inpt, batch[0].to(trainer.device))
    assert torch.equal(target, batch[1].to(trainer.device))


@pytest.mark.parametrize(
    ("invalid_batch", "expected_msg"),
    [
        (torch.tensor(10), "tuple ou un liste"),
        ({"x": torch.tensor(1), "y": torch.tensor(2)}, "tuple ou un liste"),
        (([1, 2], torch.tensor(2)), "input doit être un tenseur"),
        ((torch.tensor(1), [3, 4]), "target doit être un tenseur"),
    ],
)
def test_prepare_batch_type_errors(trainer, invalid_batch, expected_msg):
    with pytest.raises(TypeError, match=expected_msg):
        trainer._prepare_batch(invalid_batch)


@pytest.mark.parametrize(
    "wrong_length_batch",
    [
        (),
        (torch.tensor(1),),
        [torch.tensor(1), torch.tensor(2), torch.tensor(3)],
    ],
)
def test_prepare_batch_value_errors(trainer, wrong_length_batch):
    with pytest.raises(ValueError, match="contenir deux valeurs"):
        trainer._prepare_batch(wrong_length_batch)


# =====================================================================
# TESTS : _validate_device
# =====================================================================


@pytest.mark.parametrize("device_input", ["cpu", torch.device("cpu")])
def test_validate_device_cpu_valid(device_input):
    result = Trainer._validate_device(device_input)
    assert result == torch.device("cpu")


@pytest.mark.parametrize("bad_type", [123, None, ["cpu"]])
def test_validate_device_type_error(bad_type):
    with pytest.raises(TypeError, match="str ou un torch.device"):
        Trainer._validate_device(bad_type)


@pytest.mark.parametrize("bad_str", ["gpu", "cuda:abc", "device_inexistant"])
def test_validate_device_syntax_error(bad_str):
    with pytest.raises(ValueError, match="Désignation de device invalide"):
        Trainer._validate_device(bad_str)


def test_validate_device_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA n'est pas disponible"):
        Trainer._validate_device("cuda")


def test_validate_device_cuda_index_out_of_range(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    # Index 0 valide quand 1 GPU est détecté
    assert Trainer._validate_device("cuda:0") == torch.device("cuda:0")

    # Index 1 invalide quand seulement 1 GPU (index 0) est disponible
    with pytest.raises(RuntimeError, match="seulement 1 GPU détecté"):
        Trainer._validate_device("cuda:1")


# =====================================================================
# TESTS : _train_epoch
# =====================================================================


def test_train_epoch_switches_to_train_mode_and_update_weights(trainer):
    trainer.model.eval()
    assert not trainer.model.training

    initial_params = [param.clone().detach() for param in trainer.model.parameters()]

    avg_loss = trainer._train_epoch()

    assert trainer.model.training

    assert isinstance(avg_loss, float)
    assert avg_loss > 0.0

    weights_changed = any(
        not torch.equal(initial, current)
        for initial, current in zip(initial_params, trainer.model.parameters())
    )
    assert weights_changed, "Les poids du modèle n'ont pas été mis à jour"


def test_train_epoch_exact_loss_calculation(valid_components, monkeypatch):
    batch_losses = iter([1.0, 2.0, 3.0, 4.0, 5.0])

    def fake_loss_function(outputs, targets):
        return outputs.sum() * 0.0 + next(batch_losses)

    trainer = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        device="cpu",
    )
    monkeypatch.setattr(trainer, "loss_function", fake_loss_function)

    avg_loss = trainer._train_epoch()

    assert avg_loss == pytest.approx(3.0)


def test_train_epoch_empty_dataloader(valid_components):
    empty_dataset = TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    empty_loader = DataLoader(empty_dataset, batch_size=4)

    trainer = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=empty_loader,
        device="cpu",
    )

    assert trainer._train_epoch() == 0.0


# =====================================================================
# TESTS : fit
# =====================================================================


def test_fit_calls_train_epoch_and_returns_history(trainer, monkeypatch):
    simulated_losses = iter([0.9, 0.7, 0.5, 0.3, 0.1])
    call_count = 0

    def fake_train_epoch():
        nonlocal call_count
        call_count += 1
        return next(simulated_losses)

    monkeypatch.setattr(trainer, "_train_epoch", fake_train_epoch)

    history = trainer.fit()

    assert call_count == trainer.epochs
    assert isinstance(history, list)
    assert len(history) == trainer.epochs
    assert history == pytest.approx([0.9, 0.7, 0.5, 0.3, 0.1])


def test_fit_single_epoch(valid_components, monkeypatch):
    trainer = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        epochs=1,
        device="cpu",
    )
    monkeypatch.setattr(trainer, "_train_epoch", lambda: 0.42)

    history = trainer.fit()

    assert history == pytest.approx([0.42])


def test_fit_integration_reduces_loss(valid_components):
    torch.manual_seed(42)
    x = torch.randn(40, 4)
    y = (x[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True)

    model = MLP(input_size=4, output_size=2, hidden_layers=[16])
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_function=nn.CrossEntropyLoss(),
        train_loader=loader,
        epochs=15,
        device="cpu",
    )

    history = trainer.fit()

    assert len(history) == 15
    assert all(isinstance(loss, float) for loss in history)
    assert history[-1] < history[0]


# =====================================================================
# TESTS : fit
# =====================================================================


def test_evaluate_rases_when_val_loader_is_none(valid_components):
    trainer = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=None,
        device="cpu",
    )

    with pytest.raises(ValueError, match="val_loader ne doit pas être None"):
        trainer.evaluate()


@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_evaluate_restores_previous_mode_and_uses_eval_during_loop(
    trainer, monkeypatch, initial_training_mode
):
    trainer.model.train(initial_training_mode)
    observed_modes = []
    observed_gard_enabled = []

    original_forward = trainer.model.forward

    def spy_forward(x):
        observed_modes.append(trainer.model.training)
        observed_gard_enabled.append(torch.is_grad_enabled())
        return original_forward(x)

    monkeypatch.setattr(trainer.model, "forward", spy_forward)

    val_loss = trainer.evaluate()

    assert isinstance(val_loss, float)
    assert val_loss > 0.0
    assert len(observed_modes) > 0
    assert all(mode is False for mode in observed_modes)
    assert all(grad is False for grad in observed_gard_enabled)
    assert trainer.model.training is initial_training_mode


def test_evaluate_exact_loss_calculation(trainer, monkeypatch):
    batch_losses = iter([2.0, 4.0, 6.0, 8.0, 10.0])
    monkeypatch.setattr(
        trainer, "loss_function", lambda outputs, targets: torch.tensor(next(batch_losses))
    )

    val_loss = trainer.evaluate()

    assert val_loss == pytest.approx(6.0)


def test_evaluate_empty_val_loader(valid_components):
    empty_dataset = TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    empty_val_loader = DataLoader(empty_dataset, batch_size=4)

    trainer = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=empty_val_loader,
        device="cpu",
    )

    assert trainer.evaluate() == 0.0


def test_evaluate_restores_mode_even_on_exception(trainer, monkeypatch):
    trainer.model.train(True)

    def broken_forward(x):
        raise RuntimeError("Erreur simulée pendant le forward")

    monkeypatch.setattr(trainer.model, "forward", broken_forward)

    with pytest.raises(RuntimeError, match="Erreur simulée"):
        trainer.evaluate()

    assert trainer.model.training is True


# =====================================================================
# TESTS : save_model & load_model
# =====================================================================


@pytest.mark.parametrize("use_str_path", [False, True])
def test_save_model_creates_nested_dirs_and_files(trainer, tmp_path, use_str_path):
    target_path = tmp_path / "checkpoints" / "va" / "model.pt"
    path_arg = str(target_path) if use_str_path else target_path

    trainer.save_model(path_arg)

    assert target_path.is_file()
    loaded_state = torch.load(target_path, map_location="cpu", weights_only=True)
    assert loaded_state.keys() == trainer.model.state_dict().keys()


@pytest.mark.parametrize("bad_path", [123, None, ["model.pt"]])
def test_save_model_invalid_path_types(trainer, bad_path):
    with pytest.raises(TypeError, match="Path\\(\\) ou un str"):
        trainer.save_model(bad_path)


@pytest.mark.parametrize("use_str_path", [False, True])
def test_load_model_restores_saved_weights(trainer, tmp_path, use_str_path):
    save_path = tmp_path / "saved_model.pt"
    path_arg = str(save_path) if use_str_path else save_path

    original_weights = [p.clone().detach() for p in trainer.model.parameters()]
    trainer.save_model(save_path)

    with torch.no_grad():
        for param in trainer.model.parameters():
            param.fill_(99.0)

    assert not any(
        torch.equal(orig, curr)
        for orig, curr in zip(original_weights, trainer.model.parameters())
    )

    trainer.load_model(path_arg)

    for orig, restored in zip(original_weights, trainer.model.parameters()):
        assert torch.equal(orig, restored)


def test_load_model_file_not_found(trainer, tmp_path):
    missing_file = tmp_path / "inexistant.pt"

    with pytest.raises(FileNotFoundError, match="Le fichier n'existe pas"):
        trainer.load_model(missing_file)


def test_load_model_raises_when_path_is_directory(trainer, tmp_path):
    with pytest.raises(FileNotFoundError, match="Le fichier n'existe pas"):
        trainer.load_model(tmp_path)


# =====================================================================
# TESTS : save_checkpoint & load_checkpoint
# =====================================================================

@pytest.mark.parametrize("use_str_path", [False, True])
def test_save_checkpoint_creates_nested_dirs_and_valid_dict(
    trainer, tmp_path, use_str_path
):
    ckpt_path = tmp_path / "checkpoints" / "epoch_3" / "ckpt.pt"
    path_arg = str(ckpt_path) if use_str_path else ckpt_path

    trainer._train_epoch()
    trainer.save_checkpoint(path_arg, epoch=3)

    assert ckpt_path.is_file()
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    assert set(saved.keys()) == {"epoch", "model_state_dict", "optimizer_state_dict"}
    assert saved["epoch"] == 3
    assert saved["model_state_dict"].keys() == trainer.model.state_dict().keys()
    assert len(saved["optimizer_state_dict"]["state"]) > 0

def test_save_checkpoint_default_epoch_is_zero(trainer, tmp_path):
    ckpt_path = tmp_path / "default_epoch.pt"
    trainer.save_checkpoint(ckpt_path)

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 0


@pytest.mark.parametrize("bad_path", [123, None, ["ckpt.pt"]])
def test_save_checkpoint_invalid_path_type(trainer, bad_path):
    with pytest.raises(TypeError, match="str ou Path"):
        trainer.save_checkpoint(bad_path, epoch=1)


@pytest.mark.parametrize("bad_epoch", ["3", 3.5, None])
def test_save_checkpoint_invalid_epoch_type(trainer, tmp_path, bad_epoch):
    ckpt_path = tmp_path / "ckpt.pt"
    with pytest.raises(TypeError, match="epoch n'est pas un int"):
        trainer.save_checkpoint(ckpt_path, epoch=bad_epoch)


@pytest.mark.parametrize("use_str_path", [False, True])
def test_load_checkpoint_restores_model_optimizer_and_epoch(
    trainer, tmp_path, use_str_path
):
    ckpt_path = tmp_path / "checkpoint.pt"
    path_arg = str(ckpt_path) if use_str_path else ckpt_path

    # 1. Entraînement + sauvegarde à l'époque 7
    trainer._train_epoch()
    original_weights = [p.clone().detach() for p in trainer.model.parameters()]
    original_opt_state = {
        k: {sk: sv.clone() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()}
        for k, v in trainer.optimizer.state_dict()["state"].items()
    }
    trainer.save_checkpoint(ckpt_path, epoch=7)

    # 2. Modification des poids du modèle et réinitialisation de l'optimiseur
    with torch.no_grad():
        for param in trainer.model.parameters():
            param.fill_(42.0)
    trainer.optimizer.state.clear()

    # 3. Rechargement du checkpoint
    restored_epoch = trainer.load_checkpoint(path_arg)

    assert restored_epoch == 7
    for orig, restored in zip(original_weights, trainer.model.parameters()):
        assert torch.equal(orig, restored)

    # Vérification de la restauration des tenseurs internes d'Adam (ex: exp_avg)
    restored_opt_state = trainer.optimizer.state_dict()["state"]
    assert restored_opt_state.keys() == original_opt_state.keys()
    for param_id in original_opt_state:
        assert torch.equal(
            original_opt_state[param_id]["exp_avg"],
            restored_opt_state[param_id]["exp_avg"],
        )


def test_load_checkpoint_returns_zero_when_epoch_key_missing(trainer, tmp_path):
    ckpt_path = tmp_path / "legacy_ckpt.pt"
    torch.save(
        {
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
        },
        ckpt_path,
    )

    assert trainer.load_checkpoint(ckpt_path) == 0


@pytest.mark.parametrize("bad_path", [123, None, ("ckpt.pt",)])
def test_load_checkpoint_invalid_path_type(trainer, bad_path):
    with pytest.raises(TypeError, match="str ou pathlib.Path"):
        trainer.load_checkpoint(bad_path)


def test_load_checkpoint_file_not_found(trainer, tmp_path):
    missing_file = tmp_path / "absent.pt"
    with pytest.raises(FileNotFoundError, match="Le fichier n'existe pas"):
        trainer.load_checkpoint(missing_file)