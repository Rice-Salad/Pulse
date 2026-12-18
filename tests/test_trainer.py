import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from pulse.core.trainer import Trainer
from pulse.models.mlp import MLP

# =====================================================================
# FIXTURES
# =====================================================================


@pytest.fixture
def valid_components():
    """Create valid model, optimizer, loss function, and data loaders for tests."""
    input_size = 4
    output_size = 2
    model = MLP(input_size=input_size, output_size=output_size, hidden_layers=[8])
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()

    features = torch.randn(20, input_size)
    targets = torch.randint(0, output_size, (20,))
    dataset = TensorDataset(features, targets)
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
    """Instantiate a default CPU Trainer with validation data."""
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
# TESTS: __init__
# =====================================================================


def test_trainer_init_valid(valid_components):
    """Verify valid initialization attributes and device placement."""
    trainer_instance = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=None,
        epochs=10,
        device="cpu",
    )

    assert trainer_instance.device == torch.device("cpu")
    assert trainer_instance.val_loader is None
    assert trainer_instance.epochs == 10
    assert next(trainer_instance.model.parameters()).device == torch.device("cpu")


@pytest.mark.parametrize(
    ("override_key", "bad_value", "expected_msg"),
    [
        ("model", nn.Linear(4, 2), "BaseModel"),  # nn.Module but not BaseModel
        ("optimizer", "adam", "PyTorch optimizer"),
        ("loss_function", lambda x, y: x - y, "nn.Module"),
        ("train_loader", [(1, 2)], "train_loader must be a PyTorch DataLoader"),
        ("val_loader", [(1, 2)], "val_loader must be None or a PyTorch DataLoader"),
        ("epochs", 10.5, "epochs must be an int"),
        ("epochs", True, "epochs must be an int"),  # bool is a subclass of int
    ],
)
def test_trainer_init_type_errors(
    valid_components, override_key, bad_value, expected_msg
):
    """Verify TypeError is raised for invalid constructor argument types."""
    kwargs = {**valid_components, override_key: bad_value}
    with pytest.raises(TypeError, match=expected_msg):
        Trainer(**kwargs)


@pytest.mark.parametrize("invalid_epochs", [0, -1, -100])
def test_trainer_init_invalid_epochs_value(valid_components, invalid_epochs):
    """Verify ValueError is raised when epochs is zero or negative."""
    with pytest.raises(ValueError, match="strictly positive"):
        Trainer(**valid_components, epochs=invalid_epochs)


# =====================================================================
# TESTS: _prepare_batch
# =====================================================================


@pytest.mark.parametrize(
    "batch",
    [
        (torch.tensor([1.0, 2.0]), torch.tensor([0, 1])),
        [torch.tensor([1.0, 2.0]), torch.tensor([0, 1])],
    ],
)
def test_prepare_batch_valid(trainer, batch):
    """Verify valid tuple or list batches are unpacked and moved to target device."""
    inputs, targets = trainer._prepare_batch(batch)

    assert isinstance(inputs, torch.Tensor)
    assert isinstance(targets, torch.Tensor)
    assert inputs.device == trainer.device
    assert targets.device == trainer.device
    assert torch.equal(inputs, batch[0].to(trainer.device))
    assert torch.equal(targets, batch[1].to(trainer.device))


@pytest.mark.parametrize(
    ("invalid_batch", "expected_msg"),
    [
        (torch.tensor(10), "tuple or a list"),
        ({"x": torch.tensor(1), "y": torch.tensor(2)}, "tuple or a list"),
        (([1, 2], torch.tensor(2)), "input must be a PyTorch tensor"),
        ((torch.tensor(1), [3, 4]), "target must be a PyTorch tensor"),
    ],
)
def test_prepare_batch_type_errors(trainer, invalid_batch, expected_msg):
    """Verify TypeError is raised for non-sequence batches or non-tensor elements."""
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
    """Verify ValueError is raised when batch does not contain exactly two items."""
    with pytest.raises(ValueError, match="two elements"):
        trainer._prepare_batch(wrong_length_batch)


# =====================================================================
# TESTS: _validate_device
# =====================================================================


@pytest.mark.parametrize("device_input", ["cpu", torch.device("cpu")])
def test_validate_device_cpu_valid(device_input):
    """Verify CPU string and torch.device inputs normalize to torch.device('cpu')."""
    result = Trainer._validate_device(device_input)
    assert result == torch.device("cpu")


@pytest.mark.parametrize("bad_type", [123, None, ["cpu"]])
def test_validate_device_type_error(bad_type):
    """Verify TypeError is raised for unsupported device input types."""
    with pytest.raises(TypeError, match="str or a torch.device"):
        Trainer._validate_device(bad_type)


@pytest.mark.parametrize("bad_str", ["gpu", "cuda:abc", "nonexistent_device"])
def test_validate_device_syntax_error(bad_str):
    """Verify ValueError is raised for malformed device strings."""
    with pytest.raises(ValueError, match="Invalid device specification"):
        Trainer._validate_device(bad_str)


def test_validate_device_cuda_unavailable(monkeypatch):
    """Verify RuntimeError is raised when CUDA is requested but unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is not available"):
        Trainer._validate_device("cuda")


def test_validate_device_cuda_index_out_of_range(monkeypatch):
    """Verify CUDA index validation against detected GPU count."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert Trainer._validate_device("cuda:0") == torch.device("cuda:0")

    with pytest.raises(RuntimeError, match="only 1 GPU"):
        Trainer._validate_device("cuda:1")


# =====================================================================
# TESTS: _train_epoch
# =====================================================================


def test_train_epoch_switches_to_train_mode_and_update_weights(trainer):
    """Verify _train_epoch sets train mode, returns mean loss, and updates weights."""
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
    assert weights_changed, "Model weights were not updated"


def test_train_epoch_exact_loss_calculation(valid_components, monkeypatch):
    """Verify mean batch loss calculation across a training epoch."""
    batch_losses = iter([1.0, 2.0, 3.0, 4.0, 5.0])

    def fake_loss_function(outputs, targets):
        return outputs.sum() * 0.0 + next(batch_losses)

    trainer_instance = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        device="cpu",
    )
    monkeypatch.setattr(trainer_instance, "loss_function", fake_loss_function)

    avg_loss = trainer_instance._train_epoch()

    assert avg_loss == pytest.approx(3.0)


def test_train_epoch_empty_dataloader(valid_components):
    """Verify _train_epoch returns 0.0 for an empty training loader."""
    empty_dataset = TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    empty_loader = DataLoader(empty_dataset, batch_size=4)

    trainer_instance = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=empty_loader,
        device="cpu",
    )

    assert trainer_instance._train_epoch() == 0.0


# =====================================================================
# TESTS: fit
# =====================================================================


def test_fit_calls_train_epoch_and_returns_history(trainer, monkeypatch):
    """Verify fit() runs for configured epochs and records loss history."""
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
    """Verify fit() works properly when configured for a single epoch."""
    trainer_instance = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        epochs=1,
        device="cpu",
    )
    monkeypatch.setattr(trainer_instance, "_train_epoch", lambda: 0.42)

    history = trainer_instance.fit()

    assert history == pytest.approx([0.42])


def test_fit_integration_reduces_loss(valid_components):
    """Integration test verifying training decreases loss on a separable task."""
    torch.manual_seed(42)
    features = torch.randn(40, 4)
    targets = (features[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(features, targets), batch_size=8, shuffle=True)

    model = MLP(input_size=4, output_size=2, hidden_layers=[16])
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    trainer_instance = Trainer(
        model=model,
        optimizer=optimizer,
        loss_function=nn.CrossEntropyLoss(),
        train_loader=loader,
        epochs=15,
        device="cpu",
    )

    history = trainer_instance.fit()

    assert len(history) == 15
    assert all(isinstance(loss, float) for loss in history)
    assert history[-1] < history[0]


# =====================================================================
# TESTS: evaluate
# =====================================================================


def test_evaluate_raises_when_val_loader_is_none(valid_components):
    """Verify evaluate() raises ValueError when val_loader is None."""
    trainer_instance = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=None,
        device="cpu",
    )

    with pytest.raises(ValueError, match="val_loader must not be None"):
        trainer_instance.evaluate()


@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_evaluate_restores_previous_mode_and_uses_eval_during_loop(
    trainer, monkeypatch, initial_training_mode
):
    """Verify evaluate() uses eval mode without grad and restores original mode."""
    trainer.model.train(initial_training_mode)
    observed_modes = []
    observed_grad_enabled = []

    original_forward = trainer.model.forward

    def spy_forward(x):
        observed_modes.append(trainer.model.training)
        observed_grad_enabled.append(torch.is_grad_enabled())
        return original_forward(x)

    monkeypatch.setattr(trainer.model, "forward", spy_forward)

    val_loss = trainer.evaluate()

    assert isinstance(val_loss, float)
    assert val_loss > 0.0
    assert len(observed_modes) > 0
    assert all(mode is False for mode in observed_modes)
    assert all(grad is False for grad in observed_grad_enabled)
    assert trainer.model.training is initial_training_mode


def test_evaluate_exact_loss_calculation(trainer, monkeypatch):
    """Verify average validation loss computation across batches."""
    batch_losses = iter([2.0, 4.0, 6.0, 8.0, 10.0])
    monkeypatch.setattr(
        trainer, "loss_function", lambda outputs, targets: torch.tensor(next(batch_losses))
    )

    val_loss = trainer.evaluate()

    assert val_loss == pytest.approx(6.0)


def test_evaluate_empty_val_loader(valid_components):
    """Verify evaluate() returns 0.0 when val_loader has no batches."""
    empty_dataset = TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    empty_val_loader = DataLoader(empty_dataset, batch_size=4)

    trainer_instance = Trainer(
        model=valid_components["model"],
        optimizer=valid_components["optimizer"],
        loss_function=valid_components["loss_function"],
        train_loader=valid_components["train_loader"],
        val_loader=empty_val_loader,
        device="cpu",
    )

    assert trainer_instance.evaluate() == 0.0


def test_evaluate_restores_mode_even_on_exception(trainer, monkeypatch):
    """Verify training mode is restored even if forward() raises an error."""
    trainer.model.train(True)

    def broken_forward(x):
        raise RuntimeError("Simulated error during forward")

    monkeypatch.setattr(trainer.model, "forward", broken_forward)

    with pytest.raises(RuntimeError, match="Simulated error"):
        trainer.evaluate()

    assert trainer.model.training is True


# =====================================================================
# TESTS: save_model & load_model
# =====================================================================


@pytest.mark.parametrize("use_str_path", [False, True])
def test_save_model_creates_nested_dirs_and_files(trainer, tmp_path, use_str_path):
    """Verify save_model creates parent directories and writes state_dict."""
    target_path = tmp_path / "checkpoints" / "val" / "model.pt"
    path_arg = str(target_path) if use_str_path else target_path

    trainer.save_model(path_arg)

    assert target_path.is_file()
    loaded_state = torch.load(target_path, map_location="cpu", weights_only=True)
    assert loaded_state.keys() == trainer.model.state_dict().keys()


@pytest.mark.parametrize("bad_path", [123, None, ["model.pt"]])
def test_save_model_invalid_path_types(trainer, bad_path):
    """Verify TypeError is raised when saving with a non-path argument."""
    with pytest.raises(TypeError, match="Path or a str"):
        trainer.save_model(bad_path)


@pytest.mark.parametrize("use_str_path", [False, True])
def test_load_model_restores_saved_weights(trainer, tmp_path, use_str_path):
    """Verify load_model restores saved model weights accurately."""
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
    """Verify FileNotFoundError is raised when model file does not exist."""
    missing_file = tmp_path / "nonexistent.pt"

    with pytest.raises(FileNotFoundError, match="File does not exist"):
        trainer.load_model(missing_file)


def test_load_model_raises_when_path_is_directory(trainer, tmp_path):
    """Verify FileNotFoundError is raised when target path is a directory."""
    with pytest.raises(FileNotFoundError, match="File does not exist"):
        trainer.load_model(tmp_path)


# =====================================================================
# TESTS: save_checkpoint & load_checkpoint
# =====================================================================


@pytest.mark.parametrize("use_str_path", [False, True])
def test_save_checkpoint_creates_nested_dirs_and_valid_dict(
    trainer, tmp_path, use_str_path
):
    """Verify save_checkpoint saves epoch, model state, and optimizer state."""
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
    """Verify save_checkpoint defaults epoch to 0."""
    ckpt_path = tmp_path / "default_epoch.pt"
    trainer.save_checkpoint(ckpt_path)

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 0


@pytest.mark.parametrize("bad_path", [123, None, ["ckpt.pt"]])
def test_save_checkpoint_invalid_path_type(trainer, bad_path):
    """Verify TypeError is raised when checkpoint path has an invalid type."""
    with pytest.raises(TypeError, match="str or Path"):
        trainer.save_checkpoint(bad_path, epoch=1)


@pytest.mark.parametrize("bad_epoch", ["3", 3.5, None])
def test_save_checkpoint_invalid_epoch_type(trainer, tmp_path, bad_epoch):
    """Verify TypeError is raised when epoch is not an integer."""
    ckpt_path = tmp_path / "ckpt.pt"
    with pytest.raises(TypeError, match="epoch must be an int"):
        trainer.save_checkpoint(ckpt_path, epoch=bad_epoch)


@pytest.mark.parametrize("use_str_path", [False, True])
def test_load_checkpoint_restores_model_optimizer_and_epoch(
    trainer, tmp_path, use_str_path
):
    """Verify load_checkpoint restores weights, optimizer tensors, and epoch."""
    ckpt_path = tmp_path / "checkpoint.pt"
    path_arg = str(ckpt_path) if use_str_path else ckpt_path

    # 1. Train one step and save checkpoint at epoch 7
    trainer._train_epoch()
    original_weights = [p.clone().detach() for p in trainer.model.parameters()]
    original_opt_state = {
        k: {sk: sv.clone() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()}
        for k, v in trainer.optimizer.state_dict()["state"].items()
    }
    trainer.save_checkpoint(ckpt_path, epoch=7)

    # 2. Corrupt weights and clear optimizer state
    with torch.no_grad():
        for param in trainer.model.parameters():
            param.fill_(42.0)
    trainer.optimizer.state.clear()

    # 3. Restore checkpoint
    restored_epoch = trainer.load_checkpoint(path_arg)

    assert restored_epoch == 7
    for orig, restored in zip(original_weights, trainer.model.parameters()):
        assert torch.equal(orig, restored)

    # Verify Adam internal state tensors (such as exp_avg) are restored
    restored_opt_state = trainer.optimizer.state_dict()["state"]
    assert restored_opt_state.keys() == original_opt_state.keys()
    for param_id in original_opt_state:
        assert torch.equal(
            original_opt_state[param_id]["exp_avg"],
            restored_opt_state[param_id]["exp_avg"],
        )


def test_load_checkpoint_returns_zero_when_epoch_key_missing(trainer, tmp_path):
    """Verify load_checkpoint returns 0 if the checkpoint omits 'epoch'."""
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
    """Verify TypeError is raised for invalid path types in load_checkpoint."""
    with pytest.raises(TypeError, match="str or pathlib.Path"):
        trainer.load_checkpoint(bad_path)


def test_load_checkpoint_file_not_found(trainer, tmp_path):
    """Verify FileNotFoundError is raised when checkpoint file does not exist."""
    missing_file = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="File does not exist"):
        trainer.load_checkpoint(missing_file)