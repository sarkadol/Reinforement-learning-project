#!/usr/bin/env python3
import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import argparse
import matplotlib.pyplot as plt


class FrameStack:
    def __init__(self, k: int):
        self.k = k
        self.frames = None

    def reset(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: (1, H, W) grayscale
        returns stacked state: (k, H, W)
        """
        self.frames = [frame for _ in range(self.k)]
        return np.concatenate(self.frames, axis=0)

    def step(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: (1, H, W)
        returns new stacked state: (k, H, W)
        """
        self.frames.pop(0)
        self.frames.append(frame)
        return np.concatenate(self.frames, axis=0)


class ConvDQNNet(nn.Module):
    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        # input: (in_channels, 96, 96)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),   # -> (32, 23, 23)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),            # -> (64, 10, 10)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),            # -> (64, 8, 8)
            nn.ReLU(),
        )

        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(next(self.parameters()).device).float()

        if x.dim() == 3:  # (C, H, W) -> add batch
            x = x.unsqueeze(0)

        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def preprocess_obs(obs: np.ndarray) -> np.ndarray:
    """
    Convert various obs formats to a single-channel grayscale frame (1, H, W).

    Supported input shapes:
      - (H, W, 3)  : RGB color (human)  -> grayscale via equal weights (1/3, 1/3, 1/3)
      - (H, W)     : grayscale
      - (C, H, W)  : stacked grayscale (agent), use the last channel as current

    Returns:
      gray: (1, H, W) uint8
    """
    # RGB color: (H, W, 3)
    if obs.ndim == 3 and obs.shape[-1] == 3:
        gray = obs[..., :3].mean(axis=-1)

    # Plain grayscale: (H, W)
    elif obs.ndim == 2:
        gray = obs

    # Channels-first grayscale: (C, H, W) -> use the last channel as current frame
    elif obs.ndim == 3:
        gray = obs[-1]

    else:
        raise ValueError(
            f"Unsupported obs shape {obs.shape}, expected "
            "(H,W,3) or (H,W) or (C,H,W)."
        )

    gray = np.clip(gray, 0, 255).astype(np.uint8)   # (H, W)
    gray = gray[np.newaxis, :, :]                   # (1, H, W)
    return gray


def build_bc_dataset_single(npz_path: str, k: int = 4):
    """
    Build BC dataset from a single NPZ file.

    The file is expected to contain:
      - obs: can be color or grayscale (see preprocess_obs)
      - actions: (T,)
      - dones: (T,)

    Output:
      X: (N, k, 96, 96) uint8
      y: (N,) int64
    """
    data = np.load(npz_path)
    obs = data["obs"]
    actions = data["actions"]
    dones = data["dones"]

    frame_stack = FrameStack(k=k)

    states = []
    targets = []

    current_initialized = False

    for t in range(len(obs)):
        frame = preprocess_obs(obs[t])  # (1,96,96) after conversion

        if not current_initialized:
            state = frame_stack.reset(frame)    # (k,96,96)
            current_initialized = True
        else:
            state = frame_stack.step(frame)     # (k,96,96)

        states.append(state)
        targets.append(actions[t])

        if dones[t]:
            current_initialized = False  # next step will reset the stack

    X = np.stack(states).astype(np.uint8)   # (N, k, 96, 96)
    y = np.array(targets, dtype=np.int64)   # (N,)
    return X, y


def build_bc_dataset_from_dir(data_dir: str, k: int = 4):
    """
    Load all .npz from data_dir and build a flat BC dataset (states, actions).
    """
    all_states = []
    all_actions = []

    pattern = os.path.join(data_dir, "*.npz")
    files = sorted(glob.glob(pattern))

    if not files:
        raise ValueError(f"No .npz files found in {data_dir}")

    print(f"Using BC files from {data_dir}:")
    for f in files:
        print("  ", f)
        X, y = build_bc_dataset_single(f, k=k)
        all_states.append(X)
        all_actions.append(y)

    X_all = np.concatenate(all_states, axis=0)
    y_all = np.concatenate(all_actions, axis=0)

    print(f"  -> total BC samples: {X_all.shape[0]}")
    return X_all, y_all


def combine_human_agent_with_ratio(
    X_h: np.ndarray,
    y_h: np.ndarray,
    X_a: np.ndarray,
    y_a: np.ndarray,
    human_ratio: float = 0.3,
):
    """
    Oversample human samples so that in the final combined dataset
    approximately human_ratio of samples are human.

    Returns combined (X_all, y_all), shuffled.
    """
    assert 0.0 < human_ratio < 1.0, "human_ratio must be in (0,1)"

    n_h = X_h.shape[0]
    n_a = X_a.shape[0]

    if n_h == 0 or n_a == 0:
        # degenerate case, just concatenate
        X_all = np.concatenate([X_h, X_a], axis=0)
        y_all = np.concatenate([y_h, y_a], axis=0)
    else:
        # desired number of human samples given we keep all agent samples
        desired_h = int(human_ratio / (1.0 - human_ratio) * n_a)

        # sample indices from human set (with replacement if needed)
        replace = desired_h > n_h
        idx_h = np.random.choice(n_h, size=desired_h, replace=replace)

        X_h_rep = X_h[idx_h]
        y_h_rep = y_h[idx_h]

        X_all = np.concatenate([X_h_rep, X_a], axis=0)
        y_all = np.concatenate([y_h_rep, y_a], axis=0)

    # shuffle combined dataset
    perm = np.random.permutation(X_all.shape[0])
    X_all = X_all[perm]
    y_all = y_all[perm]
    print(
        f"Combined dataset: human_ratio~{human_ratio:.2f}, "
        f"total={X_all.shape[0]}"
    )
    return X_all, y_all


class CarBCDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        s = torch.as_tensor(self.X[idx], dtype=torch.float32) / 255.0  # (4,96,96)
        a = torch.as_tensor(self.y[idx], dtype=torch.long)
        return s, a


def make_dataloaders(
    dataset_type: str,
    human_dir: str,
    agent_dir: str,
    batch_size: int = 64,
    val_split: float = 0.1,
    human_ratio: float = 0.3,
):
    """
    dataset_type: 'human', 'agent', or 'both'
    human_ratio: used only for 'both' (fraction of samples that should be human)
    """
    if dataset_type == "human":
        X, y = build_bc_dataset_from_dir(human_dir, k=4)
    elif dataset_type == "agent":
        X, y = build_bc_dataset_from_dir(agent_dir, k=4)
    elif dataset_type == "both":
        X_h, y_h = build_bc_dataset_from_dir(human_dir, k=4)
        X_a, y_a = build_bc_dataset_from_dir(agent_dir, k=4)
        X, y = combine_human_agent_with_ratio(X_h, y_h, X_a, y_a, human_ratio)
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    N = X.shape[0]
    n_val = int(N * val_split)
    if n_val == 0:
        raise ValueError("Validation split too small, got 0 samples.")

    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    train_ds = CarBCDataset(X_train, y_train)
    val_ds = CarBCDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_bc_for_dataset(
    dataset_type: str,
    human_dir: str,
    agent_dir: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 64,
    lr: float = 1e-4,
    human_ratio: float = 0.3,
):
    print(f"\n=== Training BC on dataset: {dataset_type} ===")

    device = torch.device(device)

    train_loader, val_loader = make_dataloaders(
        dataset_type=dataset_type,
        human_dir=human_dir,
        agent_dir=agent_dir,
        batch_size=batch_size,
        val_split=0.1,
        human_ratio=human_ratio,
    )

    n_actions = 5  # CarRacing discrete actions
    in_channels = 4
    model = ConvDQNNet(n_actions, in_channels=in_channels).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Early stopping setup
    best_val_acc = 0.0
    epochs_no_improve = 0

    script_dir = os.path.dirname(__file__)
    best_model_path = os.path.join(script_dir, f"bc_weights_{dataset_type}.pth")

    train_losses = []
    train_accuracies = []
    val_accuracies = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for states, actions in train_loader:
            states = states.to(device)           # (B,4,96,96)
            actions = actions.to(device)         # (B,)

            logits = model(states)               # (B,5)
            loss = criterion(logits, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * states.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == actions).sum().item()
            total_samples += states.size(0)

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        # validation
        model.eval()
        val_correct = 0
        val_samples = 0
        with torch.no_grad():
            for states, actions in val_loader:
                states = states.to(device)
                actions = actions.to(device)
                logits = model(states)
                preds = logits.argmax(dim=1)
                val_correct += (preds == actions).sum().item()
                val_samples += states.size(0)

        val_acc = val_correct / val_samples if val_samples > 0 else 0.0

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        print(
            f"[{dataset_type}] Epoch {epoch}/{max_epochs} | "
            f"train loss {train_loss:.4f} | "
            f"train acc {train_acc:.3f} | "
            f"val acc {val_acc:.3f}"
        )

        # Early stopping check (on val_acc)
        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"[{dataset_type}] New best val acc {best_val_acc:.3f}, model saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"[{dataset_type}] Early stopping triggered "
                    f"after {epoch} epochs (patience={patience})."
                )
                break

    # Plot training curves
    epochs_run = range(1, len(train_losses) + 1)
    plt.figure()
    plt.plot(epochs_run, train_losses, label="train_loss")
    plt.plot(epochs_run, train_accuracies, label="train_acc")
    plt.plot(epochs_run, val_accuracies, label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(f"BC training curves ({dataset_type})")
    plt.grid(True)
    plt.legend()
    plot_path = os.path.join(script_dir, f"bc_training_{dataset_type}.png")
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()
    print(f"[{dataset_type}] Saved training curves to {plot_path}")
    print(f"[{dataset_type}] Best validation accuracy: {best_val_acc:.3f}")
    print(f"[{dataset_type}] Best model saved to {best_model_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["human", "agent", "both", "all"],
        default="all",
        help="Which dataset to train on (all = run human, agent, both).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum number of epochs (early stopping may stop earlier).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Epochs with no val improvement before early stopping.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--human-ratio",
        type=float,
        default=0.3,
        help="Target fraction of human samples when dataset='both'.",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(__file__)
    data_root = os.path.join(script_dir, "data", "preprocessed")
    human_dir = os.path.join(data_root, "human")
    agent_dir = os.path.join(data_root, "agent")

    print(f"Human preprocessed dir: {human_dir}")
    print(f"Agent preprocessed dir: {agent_dir}")

    if args.dataset == "all":
        datasets = ["human", "agent", "both"]
    else:
        datasets = [args.dataset]

    for ds in datasets:
        train_bc_for_dataset(
            dataset_type=ds,
            human_dir=human_dir,
            agent_dir=agent_dir,
            max_epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            human_ratio=args.human_ratio,
        )


if __name__ == "__main__":
    main()
