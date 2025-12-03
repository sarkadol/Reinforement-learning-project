import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------
# Team name (fill in whatever you want to submit under)
# ---------------------------------------------------------------------

TEAM_NAME = "Sarka_Diana"


# ---------------------------------------------------------------------
# Constants – must match your training script
# ---------------------------------------------------------------------

CROPPED_H = 83   # y in [0, 83)
FULL_H = 96
FULL_W = 96
IN_CHANNELS = 4  # number of stacked grayscale frames


# ---------------------------------------------------------------------
# Network architecture – must match train_cars.ConvDQNNet
# ---------------------------------------------------------------------

class ConvDQNNet(nn.Module):
    def __init__(self, n_actions: int, in_channels: int = IN_CHANNELS):
        super().__init__()
        # input: (in_channels, CROPPED_H, FULL_W) = (in_channels, 83, 96)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),   # -> (32, 19, 23)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),            # -> (64, 8, 10)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),            # -> (64, 6, 8)
            nn.ReLU(),
        )

        # After convs: (64, 6, 8) -> 64 * 6 * 8 = 3072
        self.fc = nn.Sequential(
            nn.Linear(64 * 6 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C,H,W) or (B,C,H,W) or np.ndarray
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(next(self.parameters()).device).float()

        if x.dim() == 3:   # (C, H, W) -> (1, C, H, W)
            x = x.unsqueeze(0)

        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ---------------------------------------------------------------------
# Preprocessing & frame stacking – aligned with your new training
# ---------------------------------------------------------------------

def preprocess_obs(obs: np.ndarray) -> np.ndarray:
    """
    obs: (96, 96, 3) uint8 RGB from CarRacing-v3
    return: (1, CROPPED_H, FULL_W) uint8 grayscale (no normalization yet)
            where CROPPED_H = 83, FULL_W = 96
    """
    # Crop vertically (keep y in [0, CROPPED_H))
    obs_cropped = obs[:CROPPED_H, :, :]  # (83, 96, 3)

    # RGB -> grayscale using luminance weights (same as in training)
    gray = np.dot(obs_cropped[..., :3], [0.299, 0.587, 0.114])  # (83, 96), float64
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    # Add channel dimension: (1, H, W)
    gray = gray[np.newaxis, :, :]
    return gray


class FrameStack:
    """
    Same logic as FrameStack in your training script, but for cropped frames.
    """
    def __init__(self, k: int):
        self.k = k
        self.frames = None

    def reset(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: (1, CROPPED_H, FULL_W) grayscale
        returns stacked state: (k, CROPPED_H, FULL_W)
        """
        self.frames = [frame for _ in range(self.k)]
        return np.concatenate(self.frames, axis=0)

    def step(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: (1, CROPPED_H, FULL_W)
        returns new stacked state: (k, CROPPED_H, FULL_W)
        """
        self.frames.pop(0)
        self.frames.append(frame)
        return np.concatenate(self.frames, axis=0)


class EnvironmentWrapper(gym.Wrapper):
    """
    Gym wrapper used by eval/watch_trained_agent:
    - wraps CarRacing-v3 env (discrete=continuous=False)
    - crops vertically to 83px, converts RGB -> grayscale
    - stacks last k frames along channel dimension

    It preserves the Gym API:
      reset() -> (obs, info)
      step(action) -> (obs, reward, terminated, truncated, info)

    obs is always (k, CROPPED_H, FULL_W) uint8 (stacked grayscale).
    """

    def __init__(self, env, k: int = IN_CHANNELS):
        super().__init__(env)
        self.k = k
        self.framestack = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = preprocess_obs(obs)          # (1, CROPPED_H, FULL_W)
        self.framestack = FrameStack(self.k)
        stacked = self.framestack.reset(frame)  # (k, CROPPED_H, FULL_W)
        return stacked, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        frame = preprocess_obs(obs)               # (1, CROPPED_H, FULL_W)
        stacked = self.framestack.step(frame)     # (k, CROPPED_H, FULL_W)
        return stacked, reward, terminated, truncated, info


# ---------------------------------------------------------------------
# Policy wrapper – what eval/watch_trained_agent uses
# ---------------------------------------------------------------------

class Policy:
    """
    Wrapper around ConvDQNNet.

    eval.py / watch_trained_agent.py does:
        policy = interface.Policy()
        policy.load(path_to_weights_pth)
        ...
        action = policy.act(obs)

    obs here is already (4, CROPPED_H, FULL_W) uint8 stacked grayscale from EnvironmentWrapper.
    """

    def __init__(self, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # CarRacing-v3 (discrete) has 5 actions: 0..4
        self.n_actions = 5
        self.in_channels = IN_CHANNELS

        self.net = ConvDQNNet(self.n_actions, in_channels=self.in_channels).to(self.device)
        self.net.eval()

    def load(self, path: str):
        """
        Load pre-trained weights from <path>/weights.pth.
        `path` is the full path to the .pth file (watch_trained_agent builds it).
        """
        state_dict = torch.load(path, map_location=self.device)
        self.net.load_state_dict(state_dict)
        self.net.eval()

    def act(self, obs: np.ndarray) -> int:
        """
        obs: (4, CROPPED_H, FULL_W) uint8 stacked grayscale frames
        returns: integer action in {0,1,2,3,4}
        """
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device, dtype=torch.float32) / 255.0
            if x.dim() == 3:
                x = x.unsqueeze(0)  # (1, C, H, W)

            q_values = self.net(x)          # (1, 5)
            action = int(q_values.argmax(dim=1).item())
        return action
