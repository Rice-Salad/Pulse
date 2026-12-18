from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from pulse.core.trainer import Trainer
from pulse.models.mlp import MLP


def main() -> None:
    torch.manual_seed(42)

    # 1. Build a synthetic binary classification dataset
    num_samples = 1000
    input_size = 8
    output_size = 2

    x = torch.randn(num_samples, input_size)
    y = (x[:, 0] + x[:, 1] > 0).long()

    dataset = TensorDataset(x, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 2. Initialize model, optimizer, loss function, and Trainer
    model = MLP(input_size=input_size, output_size=output_size, hidden_layers=[32, 16])
    optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    loss_function = nn.CrossEntropyLoss()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_function=loss_function,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=25,
        device="cpu",
    )

    # 3. Train and evaluate
    train_losses = trainer.fit()
    val_loss = trainer.evaluate()

    print(f"Initial train loss: {train_losses[0]:.4f}")
    print(f"Final train loss:   {train_losses[-1]:.4f}")
    print(f"Validation loss:    {val_loss:.4f}")

    # 4. Save and reload checkpoint and model weights
    checkpoint_dir = Path("checkpoints_demo")
    checkpoint_path = checkpoint_dir / "mlp_checkpoint.pt"
    weights_path = checkpoint_dir / "mlp_weights.pt"

    trainer.save_checkpoint(checkpoint_path, epoch=trainer.epochs)
    restored_epoch = trainer.load_checkpoint(checkpoint_path)
    print(f"Checkpoint loaded (epoch={restored_epoch})")

    trainer.save_model(weights_path)
    trainer.load_model(weights_path)
    print(f"Weights saved and reloaded from {weights_path}")


if __name__ == "__main__":
    main()
