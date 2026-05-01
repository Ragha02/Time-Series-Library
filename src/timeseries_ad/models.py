from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_dim, n_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(inputs)
        latent = self.to_latent(hidden[-1])
        repeated = self.from_latent(latent).unsqueeze(1).repeat(1, inputs.size(1), 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


def _make_loader(array: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tensor = torch.tensor(array, dtype=torch.float32)
    return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)


def train_autoencoder(
    model: nn.Module,
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
) -> dict[str, list[float]]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    train_loader = _make_loader(train_windows, batch_size=batch_size, shuffle=True)
    val_loader = _make_loader(val_windows, batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": []}
    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")

    for _ in tqdm(range(epochs), desc="Training LSTM autoencoder"):
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                reconstructed = model(batch)
                val_losses.append(criterion(reconstructed, batch).item())

        epoch_train = float(np.mean(train_losses))
        epoch_val = float(np.mean(val_losses))
        history["train_loss"].append(epoch_train)
        history["val_loss"].append(epoch_val)

        if epoch_val < best_val:
            best_val = epoch_val
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def reconstruction_errors(
    model: nn.Module,
    windows: np.ndarray,
    *,
    batch_size: int,
    device: str,
) -> np.ndarray:
    model.eval()
    model.to(device)
    loader = _make_loader(windows, batch_size=batch_size, shuffle=False)

    scores = []
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            reconstructed = model(batch)
            batch_errors = torch.mean((reconstructed - batch) ** 2, dim=(1, 2))
            scores.append(batch_errors.detach().cpu().numpy())
    return np.concatenate(scores, axis=0)
