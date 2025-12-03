#!/usr/bin/env python3
import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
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
      - (H, W, 3)  : RGB color -> grayscale via equal weights (1/3, 1/3, 1/3)
      - (H, W)     : grayscale
      - (C, H, W)  : stacked grayscale, use the last channel as current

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


class CarBCDataset(Dataset):
    """
    Memory-efficient BC dataset.

    - Keeps only paths + metadata in memory.
    - Uses np.load(..., mmap_mode='r') inside __getitem__, so each worker
      opens its own handle (no shared zipfile handles).
    - Builds stacked (k,96,96) state on the fly.
    - Deterministic train/val split using a hash of (file_idx, t).
    - Precomputes episode start indices per step to avoid backward scans.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        val_split: float = 0.1,
        k: int = 4,
        seed: int = 0,
    ):
        assert split in ("train", "val")
        assert 0.0 < val_split < 1.0

        self.data_dir = data_dir
        self.split = split
        self.val_split = val_split
        self.k = k
        self.seed = seed

        pattern = os.path.join(data_dir, "*.npz")
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise ValueError(f"No .npz files found in {data_dir}")

        print(f"Using BC files from {data_dir} for split={split}:")
        for f in self.files:
            print("  ", f)

        # Per-file episode start indices
        self.ep_start_for_step = []  # list of arrays, one per file

        file_ids = []
        steps = []

        for file_idx, path in enumerate(self.files):
            # Load once (no mmap) to get actions + dones and compute metadata
            d = np.load(path)
            actions = d["actions"]
            dones = d["dones"]
            T = actions.shape[0]

            # Precompute episode start index for each step in this file
            ep_start = np.empty(T, dtype=np.int32)
            curr_start = 0
            for t in range(T):
                if t == 0 or bool(dones[t - 1]):
                    curr_start = t
                ep_start[t] = curr_start
            self.ep_start_for_step.append(ep_start)

            # Deterministic split: decide train/val for each t
            for t in range(T):
                key = file_idx * 1000003 + t * 9176 + seed
                frac = (key % 10000) / 10000.0  # in [0,1)

                is_val = frac < val_split
                if (split == "val" and is_val) or (split == "train" and not is_val):
                    file_ids.append(file_idx)
                    steps.append(t)

        self.file_ids = np.asarray(file_ids, dtype=np.int32)
        self.steps = np.asarray(steps, dtype=np.int32)

        print(
            f"  -> {split} samples in {data_dir}: {self.steps.shape[0]} "
            f"(val_split={val_split})"
        )

        # Small sanity check: inspect first sample
        if self.steps.shape[0] > 0:
            s0, a0 = self.__getitem__(0)
            print(
                f"  [{split}] example state shape: {tuple(s0.shape)}, "
                f"example action: {int(a0.item())}"
            )

    def __len__(self):
        return self.steps.shape[0]

    def __getitem__(self, idx):
        file_idx = int(self.file_ids[idx])
        t = int(self.steps[idx])

        path = self.files[file_idx]

        # Each worker opens its own handle; mmap keeps obs on disk
        with np.load(path, mmap_mode="r") as d:
            obs_arr = d["obs"]
            actions_arr = d["actions"]

            # episode start for this step (precomputed)
            t_start = int(self.ep_start_for_step[file_idx][t])

            # build k-frame stack, clamping before t_start
            frames = []
            for i in range(self.k):
                idx_frame = t - (self.k - 1 - i)
                if idx_frame < t_start:
                    idx_frame = t_start
                frame = preprocess_obs(obs_arr[idx_frame])
                frames.append(frame)

            state = np.concatenate(frames, axis=0)  # (k,96,96)
            a = torch.as_tensor(actions_arr[t], dtype=torch.long)

        s = torch.as_tensor(state, dtype=torch.float32) / 255.0
        return s, a


def make_dataloaders(
    dataset_type: str,
    human_dir: str,
    agent_dir: str,
    batch_size: int = 64,
    val_split: float = 0.1,
    human_ratio: float = 0.3,
    num_workers: int = 2,
    pin_memory: bool = False,
):
    """
    dataset_type: 'human', 'agent', or 'both'
    human_ratio: used only for 'both' (fraction of samples that should be human in training)
    """
    if dataset_type == "human":
        train_ds = CarBCDataset(
            data_dir=human_dir,
            split="train",
            val_split=val_split,
            k=4,
        )
        val_ds = CarBCDataset(
            data_dir=human_dir,
            split="val",
            val_split=val_split,
            k=4,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        print(
            f"[human] DataLoaders ready: "
            f"{len(train_ds)} train samples, {len(val_ds)} val samples, "
            f"{len(train_loader)} train batches, {len(val_loader)} val batches."
        )
        return train_loader, val_loader

    if dataset_type == "agent":
        train_ds = CarBCDataset(
            data_dir=agent_dir,
            split="train",
            val_split=val_split,
            k=4,
        )
        val_ds = CarBCDataset(
            data_dir=agent_dir,
            split="val",
            val_split=val_split,
            k=4,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        print(
            f"[agent] DataLoaders ready: "
            f"{len(train_ds)} train samples, {len(val_ds)} val samples, "
            f"{len(train_loader)} train batches, {len(val_loader)} val batches."
        )
        return train_loader, val_loader

    if dataset_type == "both":
        # separate human / agent train + val datasets
        train_h = CarBCDataset(
            data_dir=human_dir,
            split="train",
            val_split=val_split,
            k=4,
        )
        train_a = CarBCDataset(
            data_dir=agent_dir,
            split="train",
            val_split=val_split,
            k=4,
        )
        val_h = CarBCDataset(
            data_dir=human_dir,
            split="val",
            val_split=val_split,
            k=4,
        )
        val_a = CarBCDataset(
            data_dir=agent_dir,
            split="val",
            val_split=val_split,
            k=4,
        )

        train_concat = ConcatDataset([train_h, train_a])
        val_concat = ConcatDataset([val_h, val_a])

        n_h = len(train_h)
        n_a = len(train_a)
        total = n_h + n_a

        if total == 0:
            raise ValueError("No samples for combined dataset 'both'.")

        # weights so that expected sampling fraction is ~human_ratio
        weights = np.empty(total, dtype=np.float32)
        if n_h > 0:
            weights[:n_h] = human_ratio / max(n_h, 1)
        if n_a > 0:
            weights[n_h:] = (1.0 - human_ratio) / max(n_a, 1)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=total,
            replacement=True,
        )

        train_loader = DataLoader(
            train_concat,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_concat,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        print(
            f"[both] DataLoaders ready: "
            f"{len(train_concat)} train samples (h={n_h}, a={n_a}), "
            f"{len(val_concat)} val samples, "
            f"{len(train_loader)} train batches, {len(val_loader)} val batches."
        )
        return train_loader, val_loader

    raise ValueError(f"Unknown dataset_type: {dataset_type}")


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
    num_workers: int = 2,
):
    print(f"\n=== Training BC on dataset: {dataset_type} ===")

    device = torch.device(device)
    print(f"[{dataset_type}] Using device: {device}")
    pin_memory = device.type == "cuda"

    train_loader, val_loader = make_dataloaders(
        dataset_type=dataset_type,
        human_dir=human_dir,
        agent_dir=agent_dir,
        batch_size=batch_size,
        val_split=0.1,
        human_ratio=human_ratio,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    n_actions = 5  # CarRacing discrete actions
    in_channels = 4
    model = ConvDQNNet(n_actions, in_channels=in_channels).to(device)
    print(f"[{dataset_type}] Model initialized.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Early stopping setup
    best_val_acc = 0.0
    epochs_no_improve = 0

    script_dir = os.path.dirname(__file__)
    weights_dir = os.path.join(script_dir, "behavior_cloned_agent")
    os.makedirs(weights_dir, exist_ok=True)
    best_model_path = os.path.join(weights_dir, f"bc_weights_{dataset_type}.pth")

    train_losses = []
    train_accuracies = []
    val_accuracies = []

    for epoch in range(1, max_epochs + 1):
        print(f"[{dataset_type}] Starting epoch {epoch}/{max_epochs}...")
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_idx, (states, actions) in enumerate(train_loader):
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

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"[{dataset_type}] Epoch {epoch}: "
                    f"processed {total_samples} samples "
                    f"(batch {batch_idx + 1}/{len(train_loader)})"
                )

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
            print(
                f"[{dataset_type}] No improvement for {epochs_no_improve} epoch(s) "
                f"(best {best_val_acc:.3f})."
            )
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
    plot_path = os.path.join(script_dir, "behavior_cloned_agent", f"bc_training_{dataset_type}.png")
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
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader workers for parallel sample loading.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device, e.g. 'cpu' or 'cuda'. If None, auto-detect.",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(__file__)
    data_root = os.path.join(script_dir, "data", "preprocessed")
    human_dir = os.path.join(data_root, "human")
    agent_dir = os.path.join(data_root, "agent")

    print(f"Human preprocessed dir: {human_dir}")
    print(f"Agent preprocessed dir: {agent_dir}")

    auto_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = args.device if args.device is not None else auto_device
    print(f"Requested device: {device} (auto-detected default: {auto_device})")

    if args.dataset == "all":
        datasets = ["human", "agent", "both"]
    else:
        datasets = [args.dataset]

    for ds in datasets:
        train_bc_for_dataset(
            dataset_type=ds,
            human_dir=human_dir,
            agent_dir=agent_dir,
            device=device,
            max_epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            human_ratio=args.human_ratio,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
