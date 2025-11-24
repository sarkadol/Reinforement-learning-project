"""
Training script skeleton for a policy-gradient agent (REINFORCE with value baseline)
on the LunarLander-v3 environment.

Fill in the TODO sections.
Run with activated venv:
    python3 train_pg.py
"""

import gymnasium as gym
from gymnasium.wrappers import TimeLimit, RecordEpisodeStatistics, ArrayConversion
import numpy as np
import torch
import torch.nn as nn
import logging
import os
from datetime import datetime
from matplotlib import pyplot as plt
from torch.distributions import Categorical


# --------------------------------------------------------------------------
# Hyperparameters
# --------------------------------------------------------------------------

GAMMA = 0.99        # discount factor
LR = 5e-4           # learning rate for Adam
EPISODES = 1000     # total number of training episodes
SEED = 42           # random seed (optional, can be changed)

# --------------------------------------------------------------------------
# Logging and plotting
# --------------------------------------------------------------------------

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d-%H%M%S")
log_file = os.path.join(log_dir, f"pg_{ts}.log")

logger = logging.getLogger("pg")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(log_file)
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)


def plot_training(episode_returns, training_losses, out_dir="plots"):
    """
    Plot episode returns and training losses and save them to files.
    """
    out_dir = os.path.join(out_dir, ts)
    os.makedirs(out_dir, exist_ok=True)

    # 1) Episode returns
    plt.figure()
    plt.plot(episode_returns, label="Episode return")
    if len(episode_returns) >= 10:
        window = 10
        mov_avg = np.convolve(
            episode_returns,
            np.ones(window) / window,
            mode="valid"
        )
        plt.plot(range(window - 1, len(episode_returns)), mov_avg,
                 label=f"Moving average ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "returns.png"))
    plt.close()

    # 2) Training losses
    if len(training_losses) > 0:
        plt.figure()
        plt.plot(training_losses, label="Training loss")
        plt.xlabel("Update step")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "losses.png"))
        plt.close()


# --------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------

class PolicyNet(nn.Module):
    """
    Policy network: takes state as input, outputs action logits.
    Use with torch.distributions.Categorical(logits=...).
    """
    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.input_layer = nn.Linear(obs_dim, 128)
        self.hidden_layer1 = nn.ReLU()
        self.hidden_layer2 = nn.Linear(128, 128)
        self.hidden_layer3 = nn.ReLU()
        self.output_layer = nn.Linear(128, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: returns logits over actions.
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(next(self.parameters()).device).float()
        elif x.dim() == 1:
            x = x.unsqueeze(0)

        x = self.input_layer(x)
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.output_layer(x)  # logits
        return x


class ValueNet(nn.Module):
    """
    Value network: takes state as input, outputs scalar V(s).
    """
    def __init__(self, obs_dim: int):
        super().__init__()
        self.input_layer = nn.Linear(obs_dim, 128)
        self.hidden_layer1 = nn.ReLU()
        self.hidden_layer2 = nn.Linear(128, 128)
        self.hidden_layer3 = nn.ReLU()
        self.output_layer = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: returns V(s) as a scalar (or batch of scalars).
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(next(self.parameters()).device).float()
        elif x.dim() == 1:
            x = x.unsqueeze(0)

        x = self.input_layer(x)
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.output_layer(x)  # (batch_size, 1)
        return x.squeeze(-1)      # (batch_size,)


# --------------------------------------------------------------------------
# Environment factory
# --------------------------------------------------------------------------

def make_env(seed: int | None = None):
    """
    Create the LunarLander-v3 environment with wrappers.
    """
    env = gym.make("LunarLander-v3")
    env = TimeLimit(env=env, max_episode_steps=1000)
    env = ArrayConversion(env=env, env_xp=np, target_xp=torch)
    env = RecordEpisodeStatistics(env=env, stats_key='episode', buffer_length=10)

    if seed is not None:
        env.reset(seed=seed)

    return env


# --------------------------------------------------------------------------
# TODO: Implement these functions yourself
# --------------------------------------------------------------------------

def select_action(policy_net: PolicyNet,
                  state: torch.Tensor) -> tuple[int, torch.Tensor]:
    """
    Given the current state, use policy_net to sample an action.

    Input:
    - current state observation
    - policy network

    Return:
    - selected_action to make a step in the env
    - logarithm of this action's probability for computing the loss

    """
    # Get logits for each action from the network
    logits = policy_net(state)

    # Create categorical distribution from logits and sample action
    dist = Categorical(logits=logits)
    action = dist.sample()

    # Log prob of that action
    log_prob = dist.log_prob(action)

    return action.item(), log_prob


def compute_returns(rewards: list[float],
                    gamma: float = GAMMA) -> torch.Tensor:
    """
    Compute discounted returns G_t from a list of rewards for one episode.
    Each action at time t is rewarded or punished according to how good the future after that action was.

    Input:
    [r0, r1, ..., r_T-1] - immediate rewards after each action taken
    gamma

    Return:
    [G0, G1, ..., G_{T-1}] - how good each taken action was (Did it lead to good or worse rewards afterwards?)

    - G_t = r_t + gamma * G_{t+1}
    - G_t = r_t + gamma * r_(t+1) + gamma^2 * r_(t+2) + ...
    - Return a 1D tensor of shape (T,) where T is episode length

    """
    G = 0.0
    returns = []

    for r in reversed(rewards):
        G = r + gamma * G
        returns.append(G)

    returns.reverse()
    return torch.tensor(returns, dtype=torch.float32)


def train(num_episodes: int = EPISODES,
          device: str = "cpu"):
    """
    TODO:
    Train a policy-gradient agent on LunarLander-v3 using REINFORCE with
    a value baseline.

    Expected structure (you decide the exact implementation):
    - Create env = make_env(SEED)
    - Get obs_dim and n_actions from env
    - Create PolicyNet and ValueNet, move to device
    - Create optimizers (e.g. one Adam for both, or separate)
    - For each episode:
        * Reset env, collect:
            states, actions, rewards, log_probs, values
          until done.
        * Compute returns G_t using compute_returns(...)
        * Compute advantages A_t = G_t - V(s_t)
        * Compute policy loss:
              L_policy = -sum(log_prob_t * advantage_t)
        * Compute value loss:
              L_value = MSE(V(s_t), G_t)
        * Combine losses and call backward() and optimizer.step()
        * Track episode return and total loss for plotting
    - Return episode_returns, training_losses
    """
    pass


if __name__ == "__main__":
    returns, losses = train(num_episodes=EPISODES)
    plot_training(returns, losses)
