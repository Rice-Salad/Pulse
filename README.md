# Pulse

A lightweight, modular PyTorch training framework built with a focus on clean architecture, strict input validation, safe inference, and unit testing.

## Features

- **`BaseModel` (`core.base_model`)**
  - Abstract base class inheriting from `torch.nn.Module` and `abc.ABC`.
  - Safe `predict()` method that automatically switches to `eval()` mode, disables gradients (`torch.no_grad()`), and restores the previous training mode via a `try...finally` block.
  - Built-in `count_parameters()` helper to count trainable parameters (`requires_grad=True`).
- **`Trainer` (`core.trainer`)**
  - Strict type and value validation for model, optimizer, loss function, dataloaders, epochs, and device (`cpu` / `cuda`).
  - Automatic batch preparation and device placement (`_prepare_batch()`).
  - Full training loop (`fit()`) returning epoch loss history.
  - Evaluation loop (`evaluate()`) on validation data with `eval()`, `torch.no_grad()`, and mode restoration.
  - Persistence helpers:
    - `save_model()` / `load_model()` for `state_dict` weights only (`weights_only=True`).
    - `save_checkpoint()` / `load_checkpoint()` for full training state (epoch, model weights, and optimizer state).
- **`MLP` (`models.mlp`)**
  - Flexible Multi-Layer Perceptron implementation inheriting from `BaseModel` with configurable `hidden_layers` and `ReLU` activations.
- **Examples (`examples/`)**
  - `demo_base_model.py`: Demonstrates subclassing `BaseModel`, counting trainable vs. frozen parameters, and verifying safe/deterministic `predict()` behavior.
  - `demo_mlp.py`: Demonstrates instantiating `MLP`, checking parameter counts and output tensor shapes, and running predictions.
  - `demo_trainer.py`: Demonstrates end-to-end training on a synthetic dataset with train/validation splits, evaluation, and checkpoint/weight saving and loading.
- **Test Suite (`tests/`)**
  - Unit tests written with `pytest` covering `BaseModel`, `MLP`, and `Trainer` (including edge cases and error handling).

## Project Structure

```text
Pulse/
├── core/
│   ├── __init__.py
│   ├── base_model.py
│   └── trainer.py
├── models/
│   ├── __init__.py
│   └── mlp.py
├── examples/
│   ├── base_model_demo.py
│   ├── MLP_demo.py
│   └── trainer_demo.py
├── tests/
│   ├── test_base_model.py
│   ├── test_mlp.py
│   └── test_trainer.py
├── pyproject.toml
├── .gitignore
├── LICENSE
└── README.md
```

## Requirements

- Python `>= 3.10`
- Dependencies listed in `requirements.txt` (`torch`, `pytest`)

## Installation

Clone the repository, install the dependencies, and install the package in editable mode:

```bash
git clone [https://github.com/Rice-Salad/Pulse.git](https://github.com/Rice-Salad/Pulse.git)
cd Pulse
pip install -r requirements.txt
pip install --upgrade setuptools wheel
pip install --no-build-isolation -e .

## Running Examples

Once installed in editable mode, run any of the demo scripts from the project root:

```bash
python examples/base_model_demo.py
python examples/MLP_demo.py
python examples/trainer_demo.py
```

## Quick Start

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from core.trainer import Trainer
from models.mlp import MLP

# 1. Create a synthetic dataset
torch.manual_seed(42)
X = torch.randn(1000, 16)
y = (X[:, 0] + X[:, 1] > 0).long()

dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 2. Initialize model, optimizer, loss, and trainer
model = MLP(input_size=16, output_size=2, hidden_layers=[32, 16])
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
criterion = nn.CrossEntropyLoss()

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    loss_function=criterion,
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=20,
    device="cpu",
)

# 3. Train and evaluate
train_losses = trainer.fit()
val_loss = trainer.evaluate()

print(f"Final train loss: {train_losses[-1]:.4f}")
print(f"Validation loss : {val_loss:.4f}")

# 4. Save and load a checkpoint
trainer.save_checkpoint("checkpoints/mlp_checkpoint.pt", epoch=20)
last_epoch = trainer.load_checkpoint("checkpoints/mlp_checkpoint.pt")
print(f"Resumed from epoch: {last_epoch}")
```

## Running Tests

Run the unit test suite from the project root:

```bash
pytest
```

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.