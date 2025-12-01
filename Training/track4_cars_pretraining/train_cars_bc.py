import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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
    obs: (96, 96, 3) uint8 RGB from env
    return: (1, 96, 96) uint8 grayscale (no normalization yet)
    """
    # RGB -> grayscale using luminance weights
    gray = np.dot(obs[..., :3], [0.299, 0.587, 0.114])  # (96, 96), float64
    # gray = np.dot(obs[..., :3], [1/3,1/3,1/3])  # (96, 96), float64


    # Clip & convert back to uint8
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    # Add channel dimension: (1, H, W)
    gray = gray[np.newaxis, :, :]
    return gray

import glob

def build_bc_dataset_from_dir(data_dir: str, k: int = 4):
    all_states = []
    all_actions = []

    pattern = os.path.join(data_dir, "*.npz")
    files = sorted(glob.glob(pattern))

    if not files:
        raise ValueError(f"No .npz files found in {data_dir}")

    print("Using BC files:")
    for f in files:
        print("  ", f)
        X, y = build_bc_dataset_single(f, k=k)
        all_states.append(X)
        all_actions.append(y)

    X_all = np.concatenate(all_states, axis=0)
    y_all = np.concatenate(all_actions, axis=0)

    print(f"Total BC samples: {X_all.shape[0]}")
    return X_all, y_all


def build_bc_dataset_single(npz_path: str, k: int = 4):
    data = np.load(npz_path)
    obs = data["obs"]          # (T, 96, 96, 3)
    actions = data["actions"]  # (T,)
    dones = data["dones"]      # (T,)

    frame_stack = FrameStack(k=k)

    states = []
    targets = []

    current_initialized = False

    for t in range(len(obs)):
        frame = preprocess_obs(obs[t])  # (1,96,96)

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

class CarBCDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        # return tensors, normalized the same way as in DQN
        s = torch.as_tensor(self.X[idx], dtype=torch.float32) / 255.0  # (4,96,96)
        a = torch.as_tensor(self.y[idx], dtype=torch.long)
        return s, a

def make_dataloaders(data_dir, batch_size=64, val_split=0.1):
    X, y = build_bc_dataset_from_dir(data_dir, k=4)
    N = X.shape[0]
    n_val = int(N * val_split)

    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    train_ds = CarBCDataset(X_train, y_train)
    val_ds   = CarBCDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_bc(npz_path: str,
             device: str = "cuda" if torch.cuda.is_available() else "cpu",
             epochs: int = 5,
             batch_size: int = 64,
             lr: float = 1e-4):
    device = torch.device(device)

    # 1) data
    train_loader, val_loader = make_dataloaders(npz_path, batch_size=batch_size)

    # 2) model – same ConvDQNNet, treated as a classifier
    n_actions = 5  # CarRacing discrete actions
    in_channels = 4
    model = ConvDQNNet(n_actions, in_channels=in_channels).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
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

        # simple validation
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

        print(f"Epoch {epoch+1}/{epochs} | "
              f"train loss {train_loss:.4f} | "
              f"train acc {train_acc:.3f} | "
              f"val acc {val_acc:.3f}")

    # 3) save pretrained weights
    out_path = os.path.join(os.path.dirname(__file__), "bc_weights.pth")
    torch.save(model.state_dict(), out_path)
    print(f"Saved BC weights to {out_path}")

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    train_loader, val_loader = make_dataloaders(data_dir)
