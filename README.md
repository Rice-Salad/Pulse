# Pulse

A lightweight, modular PyTorch training framework built with a focus on clean architecture, strict input validation, safe inference, and unit testing.

## Features

- **`BaseModel` (`pulse.core.base_model`)**
  - Abstract base class inheriting from `torch.nn.Module` and `abc.ABC`.
  - Safe `predict()` method that automatically switches to `eval()` mode, disables gradients (`torch.no_grad()`), and restores the previous training mode via a `try...finally` block.
  - Built-in `count_parameters()` helper to count trainable parameters (`requires_grad=True`).
- **`Trainer` (`pulse.core.trainer`)**
  - Strict type and value validation for model, optimizer, loss function, dataloaders, epochs, and device (`cpu` / `cuda`).
  - Automatic batch preparation and device placement (`_prepare_batch()`).
  - Full training loop (`fit()`) returning epoch loss history.
  - Evaluation loop (`evaluate()`) on validation data with `eval()`, `torch.no_grad()`, and mode restoration.
  - Persistence helpers:
    - `save_model()` / `load_model()` for `state_dict` weights only (`weights_only=True`).
    - `save_checkpoint()` / `load_checkpoint()` for full training state (epoch, model weights, and optimizer state).
- **`MLP` (`pulse.models.mlp`)**
  - Flexible Multi-Layer Perceptron implementation inheriting from `BaseModel` with configurable `hidden_layers` and `ReLU` activations.
- **Examples (`exemples/`)**
  - `base_model_demo.py`: Demonstrates subclassing `BaseModel`, counting trainable vs. frozen parameters, and verifying safe/deterministic `predict()` behavior.
  - `MLP_demo.py`: Demonstrates instantiating `MLP`, checking parameter counts and output tensor shapes, and running predictions.
  - `trainer_demo.py`: Demonstrates end-to-end training on a synthetic dataset with train/validation splits, evaluation, and checkpoint/weight saving and loading.
- **Test Suite (`tests/`)**
  - Unit tests written with `pytest` covering `BaseModel`, `MLP`, and `Trainer` (including edge cases and error handling).

## Project Structure

```text
Pulse/
├── pulse/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── base_model.py
│   │   └── trainer.py
│   └── models/
│       ├── __init__.py
│       └── mlp.py
├── exemples/
│   ├── base_model_demo.py
│   ├── MLP_demo.py
│   └── trainer_demo.py
├── tests/
│   ├── test_base_model.py
│   ├── test_mlp.py
│   └── test_trainer.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md

```

## Requirements

* Python `>= 3.10`
* Dependencies listed in `requirements.txt` (`torch`, `pytest`)

## Installation

Clone the repository, install the dependencies, and install the package in editable mode so `pulse` can be imported from any project on your machine:

```bash
git clone [https://github.com/Rice-Salad/Pulse.git](https://github.com/Rice-Salad/Pulse.git)
cd Pulse
pip install -r requirements.txt
pip install --upgrade setuptools wheel
pip install --no-build-isolation -e .
```

### Verify Global Import

From any directory, check that Python can import `pulse`:

```bash
python -c "import pulse; print(pulse.MLP, pulse.Trainer, pulse.BaseModel)"
```

### VS Code / Pylance Resolution (Optional)

If your code runs properly but VS Code / Pylance still shows `Import "pulse..." could not be resolved` in an external project folder:

1. **Ensure the right Python interpreter is selected** in the bottom-right corner of VS Code.
2. **Add a `.pth` file pointing to the repo** in your Python `site-packages`:
```powershell
python -c "import site, os; open(os.path.join(site.getsitepackages()[0], 'pulse.pth'), 'w').write(r'C:\path\to\Pulse\n')"
```


3. **Or add `extraPaths` in `.vscode/settings.json`** of the external workspace:
```json
{
    "python.analysis.extraPaths": [
        "C:\\path\\to\\Pulse"
    ]
}
```


4. **Restart the language server**: `Ctrl + Shift + P` → `Python: Restart Language Server`.

### Uninstall

To remove `pulse` from your Python environment:

```bash
pip uninstall pulse
```

*(If you created a `pulse.pth` file manually, delete it from `site-packages` as well.)*

## Running Examples

Once installed in editable mode, run any of the demo scripts from the project root:

```bash
python exemples/base_model_demo.py
python exemples/MLP_demo.py
python exemples/trainer_demo.py
```

## Quick Start

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

import pulse
# Or import directly:
# from pulse import MLP, Trainer
# from pulse.core.trainer import Trainer
# from pulse.models.mlp import MLP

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
model = pulse.MLP(input_size=16, output_size=2, hidden_layers=[32, 16])
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
criterion = nn.CrossEntropyLoss()

trainer = pulse.Trainer(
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