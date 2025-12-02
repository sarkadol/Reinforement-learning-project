""" Training script skeleton for a policy-gradient agent (REINFORCE with value baseline) on the LunarLander-v3 environment. """ """ Training script for a DQN agent 
on CarRacing-v3 environment. Change the hyperparameters below.

Run with activated venv:
python3 train_dqn.py

"""
import gymnasium as gym
from gymnasium.wrappers import TimeLimit, RecordEpisodeStatistics
import numpy as np
import torch
import torch.nn as nn
import logging
import os
from datetime import datetime

from matplotlib import pyplot as plt

# Hyperparameters, constants
# --------------------------------------------------------------------------
POLYAK_AVG = 0.008
BUFFER_TRESHOLD = 50_000  # Only start learning when we have enough data (steps)
BUFFER_CAPACITY = 500_000  # When reach capacity, overwrite old data
MINIBATCH_SIZE = 64  # Minibatch size for each gradient step
GAMMA = 0.98  # Gamma parameter for target update
LR = 5e-5  # Learning rate for the ADAM optimizer
EPSILON = 1  # Parameter for epsilon-greedy exploration
EPS_MIN = 0.05  # Minimal value for epsilon
EPS_DECAY = 0.9995  # Decay rate for exponential decay

EPISODES = 1_000
SKIP_FRAMES_AT_START = 50   # skip the zoom in frames

# Cropped observation height
CROPPED_H = 83   # y in [0, 83), original was 96
FULL_H = 96
FULL_W = 96

# --------------------------------------------------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(script_dir, "logs")
os.makedirs(log_dir, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d-%H%M%S")
log_file = os.path.join(log_dir, f"dqn_{ts}.log")

logger = logging.getLogger("dqn")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(log_file)
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)


def plot_training(episode_returns, training_losses, eps_history=None, out_dir="plots"):
    out_dir = os.path.join(script_dir, out_dir, ts)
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
    plt.title("Episode returns")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "returns.png"))
    plt.close()

    # 2) Losses
    if len(training_losses) > 0:
        plt.figure()
        plt.plot(training_losses)
        plt.xlabel("Optimization step")
        plt.ylabel("Loss")
        plt.title("TD loss")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "loss.png"))
        plt.close()

    # 3) Epsilon
    if eps_history is not None and len(eps_history) > 0:
        plt.figure()
        plt.plot(eps_history)
        plt.xlabel("Episode")
        plt.ylabel("Epsilon")
        plt.title("Exploration epsilon")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "epsilon.png"))
        plt.close()

    # Save returns and losses to CSV for later plotting
    returns_path = os.path.join(out_dir, f"dqn_{ts}_returns.csv")
    losses_path = os.path.join(out_dir, f"dqn_{ts}_losses.csv")

    np.savetxt(returns_path, np.array(episode_returns), delimiter=",", header="episode_return", comments="")
    if len(training_losses) > 0:
        np.savetxt(losses_path, np.array(training_losses), delimiter=",", header="loss", comments="")

    logger.info(f"Saved training traces to {returns_path} and {losses_path}")


# ---------------------------------------------------------------------------

class ConvDQNNet(nn.Module):
    def __init__(self, n_actions: int, in_channels: int = 4):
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
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(next(self.parameters()).device).float()

        if x.dim() == 3:  # (C, H, W) -> add batch
            x = x.unsqueeze(0)

        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...]):
        """
        A simple replay buffer to store transitions (s, a, r, s', done).
        """

        # if the max capacity is reached, we overwrite old data (tracked by position)
        self.capacity = capacity
        self.position = 0
        self.full_capacity_reached = False
        self.obs_shape = obs_shape

        self.states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        """
        Add one transition into the buffer and forget the oldest if at capacity.
        """

        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = done

        # rewrite if at capacity and start from 0 again
        # if position = capacity-1 -> next position = 0
        self.position = (self.position + 1) % self.capacity

        if self.position == 0:
            self.full_capacity_reached = True

    def sample(self, batch_size: int):
        """
        Returns a random batch (states, actions, rewards, next_states, dones) from the buffer.
        """

        buffer_size = len(self)
        if buffer_size == 0:
            raise ValueError("ReplayBuffer is empty")

        i = np.random.randint(0, buffer_size, size=batch_size)
        batch_states = self.states[i]
        batch_actions = self.actions[i]
        batch_rewards = self.rewards[i]
        batch_next_states = self.next_states[i]
        batch_dones = self.dones[i]

        return batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones

    def __len__(self):
        """
        How many transitions are currently stored - the custom-made len(buffer) function.
        """

        if self.full_capacity_reached:
            return self.capacity
        else:
            return self.position


class FrameStack:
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


def make_env(seed: int | None = None):
    env = gym.make("CarRacing-v3", continuous=False, render_mode=None)

    # Optional but useful:
    env = TimeLimit(env=env, max_episode_steps=1000)
    env = RecordEpisodeStatistics(env=env, stats_key="episode", buffer_length=10)

    if seed is not None:
        env.reset(seed=seed)

    return env


def epsilon_greedy_action(q_net: ConvDQNNet, observed_state: torch.Tensor,
                          epsilon: float, n_actions: int) -> int:
    """
    Return an action index (int) using epsilon-greedy rule.

    Possible actions for Car Racing:
    0: do nothing
    1: steer right
    2: steer left
    3: gas
    4: brake
    """

    # sample u ~ U(0,1)
    u = np.random.rand()

    if u < epsilon:
        return np.random.randint(low=0, high=n_actions)
    else:
        with torch.no_grad():
            # observed_state: (C, H, W) -> add batch if needed
            if observed_state.dim() == 3:
                obs_batch = observed_state.unsqueeze(0)
            else:
                obs_batch = observed_state

            # normalize to [0,1] like in optimize_step
            obs_batch = obs_batch / 255.0

            q_values = q_net(obs_batch)
            chosen_action = q_values.argmax(dim=1).item()
        return chosen_action

def compute_occlusion_map(
    q_net: ConvDQNNet,
    state: np.ndarray,
    device: torch.device,
    patch_h: int = 8,
    patch_w: int = 8,
    stride: int = 4,
) -> np.ndarray:
    """
    Compute a simple occlusion sensitivity map.

    state: (C, H, W) uint8, here (4, CROPPED_H, FULL_W)
    returns: 2D heatmap of shape (n_rows, n_cols) with Q-drop values
    """
    assert state.ndim == 3, f"Expected (C,H,W), got {state.shape}"

    C, H, W = state.shape

    # Baseline Q for the *best* action
    state_t = torch.as_tensor(state, device=device, dtype=torch.float32) / 255.0
    state_t = state_t.unsqueeze(0)  # (1, C, H, W)

    was_training = q_net.training
    q_net.eval()
    with torch.no_grad():
        q_values = q_net(state_t)              # (1, n_actions)
        baseline_q, _ = torch.max(q_values, dim=1)  # (1,)
        baseline_q = baseline_q.item()

    # Number of sliding positions
    n_rows = (H - patch_h) // stride + 1
    n_cols = (W - patch_w) // stride + 1
    heatmap = np.zeros((n_rows, n_cols), dtype=np.float32)

    # Slide patch
    with torch.no_grad():
        for i in range(n_rows):
            y = i * stride
            for j in range(n_cols):
                x = j * stride

                # Copy state and zero out patch
                occluded = state.copy()
                occluded[:, y:y+patch_h, x:x+patch_w] = 0

                occluded_t = torch.as_tensor(occluded, device=device, dtype=torch.float32) / 255.0
                occluded_t = occluded_t.unsqueeze(0)

                q_occ = q_net(occluded_t)
                q_occ_max, _ = torch.max(q_occ, dim=1)
                q_occ_max = q_occ_max.item()

                # Drop in Q-value
                delta = baseline_q - q_occ_max
                heatmap[i, j] = max(delta, 0.0)

    if was_training:
        q_net.train()

    # Normalize for visualization (avoid division by 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap


def save_occlusion_plot(
    heatmap: np.ndarray,
    episode: int,
    out_dir: str,
):
    """
    Save a visualization of the occlusion heatmap.
    """
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()
    plt.imshow(heatmap, origin="lower", interpolation="bilinear")
    plt.colorbar(label="Relative importance")
    plt.title(f"Occlusion map - episode {episode}")
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"occlusion_ep{episode:05d}.png")
    plt.savefig(out_path)
    plt.close()


def preprocess_obs(obs: np.ndarray) -> np.ndarray:
    """
    obs: (96, 96, 3) uint8 RGB from env
    return: (1, CROPPED_H, FULL_W) uint8 grayscale (no normalization yet)
            where CROPPED_H = 83, FULL_W = 96
    """
    # Optional: crop vertically first (y in [0, CROPPED_H))
    obs_cropped = obs[:CROPPED_H, :, :]  # (83, 96, 3)

    # RGB -> grayscale using luminance weights
    gray = np.dot(obs_cropped[..., :3], [0.299, 0.587, 0.114])  # (83, 96), float64

    # Clip & convert back to uint8
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    # Add channel dimension: (1, H, W)
    gray = gray[np.newaxis, :, :]
    return gray


def optimize_step(q_online: ConvDQNNet, q_target: ConvDQNNet, replay: ReplayBuffer,
                  optimizer: torch.optim.Optimizer, batch_size: int,
                  gamma: float, device: torch.device):
    """
    One Double-DQN gradient step.
    """
    states, actions, rewards, next_states, done = replay.sample(batch_size)

    # 2) Convert to torch tensors on the right device
    states_t = torch.as_tensor(states, device=device, dtype=torch.float32) / 255.0
    actions_t = torch.as_tensor(actions, device=device, dtype=torch.int64)  # (B,)
    rewards_t = torch.as_tensor(rewards, device=device, dtype=torch.float32)  # (B,)
    next_states_t = torch.as_tensor(next_states, device=device, dtype=torch.float32) / 255.0
    done_t = torch.as_tensor(done, device=device, dtype=torch.float32)  # (B,)

    # Main network q-values - Q(s, a, \theta)
    q_values = q_online(states_t)
    q_values = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        # Choose best action for each next_state
        q_values_next = q_online(next_states_t)
        next_actions_best = q_values_next.argmax(dim=1)

        # Q values of target network
        q_values_next_target = q_target(next_states_t)
        q_values_next_target = q_values_next_target.gather(1, next_actions_best.unsqueeze(1)).squeeze(1)

        # Computation of the update target
        target = rewards_t + gamma * q_values_next_target * (1 - done_t)

    loss_fun = torch.nn.functional.mse_loss(q_values, target)

    optimizer.zero_grad()
    loss_fun.backward()
    optimizer.step()

    return loss_fun.item()


def train(num_episodes: int = 500, device: str = "cpu"):
    """
    Train a DQN agent on CarRacing-v3 environment.
    """
    env = make_env()
    n_actions = env.action_space.n  # discrete actions (0..4)

    device = torch.device(device)

    in_channels = 4
    q_online = ConvDQNNet(n_actions, in_channels=in_channels).to(device)
    q_target = ConvDQNNet(n_actions, in_channels=in_channels).to(device)
    q_target.load_state_dict(q_online.state_dict())

    optimizer = torch.optim.Adam(q_online.parameters(), lr=LR)

    # this stores the transitions so we can sample from them during learning
    obs_shape = (in_channels, CROPPED_H, FULL_W)  # (4, 83, 96)
    replay = ReplayBuffer(capacity=BUFFER_CAPACITY, obs_shape=obs_shape)

    frame_stack = FrameStack(k=in_channels)

    global_step = 0
    epsilon = EPSILON  # cannot use EPSILON directly since it is modified in the loop
    episode_returns = []  # for plotting later
    training_losses = []  # for plotting later

    logger.info("Starting training...")
    logger.info("---------------Parameters---------------")
    logger.info(f"Learning rate: {LR}")
    logger.info(f"Gamma: {GAMMA}")
    logger.info(f"Epsilon start: {EPSILON}, min: {EPS_MIN}, decay: {EPS_DECAY}")
    logger.info(f"Polyak averaging factor: {POLYAK_AVG}")
    logger.info(f"Replay buffer size: {BUFFER_CAPACITY}, learning starts at: {BUFFER_TRESHOLD}")
    logger.info(f"Minibatch size: {MINIBATCH_SIZE}")
    logger.info(f"Device: {device}")
    logger.info(f"Cropped obs size: ({CROPPED_H}, {FULL_W})")
    logger.info("---------------------------------------")

    for episode in range(num_episodes):
        obs, info = env.reset()
        frame = preprocess_obs(obs)  # (1, CROPPED_H, FULL_W)
        state = frame_stack.reset(frame)  # (4, CROPPED_H, FULL_W)

        done = False
        episode_return = 0.0
        steps_in_episode = 0

        while not done:
            global_step += 1
            steps_in_episode += 1

            # state is numpy (4, CROPPED_H, FULL_W); convert to tensor for action selection
            state_tensor = torch.as_tensor(state, device=device, dtype=torch.float32)

            action = epsilon_greedy_action(q_online, state_tensor, epsilon, n_actions)

            next_obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            episode_return += float(reward)

            next_frame = preprocess_obs(next_obs)  # (1, CROPPED_H, FULL_W)
            next_state = frame_stack.step(next_frame)  # (4, CROPPED_H, FULL_W)

            if steps_in_episode > SKIP_FRAMES_AT_START:
                # skip first frames that are zoomed
                # store transition in replay
                replay.add(
                    state,
                    int(action),
                    float(reward),
                    next_state,
                    float(done),
                )

            state = next_state

            if len(replay) >= BUFFER_TRESHOLD:
                if len(replay) == BUFFER_TRESHOLD:
                    logger.info("Collected enough observations, starting training")
                loss = optimize_step(
                    q_online, q_target, replay, optimizer,
                    batch_size=MINIBATCH_SIZE, gamma=GAMMA, device=device
                )
                training_losses.append(loss)

                # Polyak averaging
                target_state_dict = q_target.state_dict()
                online_state_dict = q_online.state_dict()
                for key in online_state_dict:
                    target_state_dict[key] = (
                        online_state_dict[key] * POLYAK_AVG
                        + target_state_dict[key] * (1 - POLYAK_AVG)
                    )
                q_target.load_state_dict(target_state_dict)

            epsilon = max(EPS_MIN, epsilon * EPS_DECAY)

        episode_returns.append(episode_return)

        ep_info = info.get("episode")
        if ep_info is not None:
            logger.info(f"Episode {episode + 1}/{num_episodes} finished, return= {ep_info['r']:.2f}")
            logger.debug(f"full info: {info}")
        else:
            logger.info(f"Episode {episode + 1}/{num_episodes} finished.")

        # Occasionally compute an occlusion map for the final state of the episode
        if (episode + 1) % 50 == 0:
            try:
                # state is the last stacked state from this episode (4, CROPPED_H, FULL_W)
                heatmap = compute_occlusion_map(
                    q_net=q_online,
                    state=state,
                    device=device,
                    patch_h=8,
                    patch_w=8,
                    stride=4,
                )
                occ_dir = os.path.join(script_dir, "plots", ts, "occlusion")
                save_occlusion_plot(heatmap, episode + 1, occ_dir)
                logger.info(f"Saved occlusion map for episode {episode + 1} to {occ_dir}")
            except Exception as e:
                logger.warning(f"Failed to compute occlusion map at episode {episode + 1}: {e}")


    env.close()

    # Save final trained weights for interface.py
    script_dir_local = os.path.dirname(os.path.abspath(__file__))
    agent_dir = os.path.join(script_dir_local, "agent")
    os.makedirs(agent_dir, exist_ok=True)
    weights_path = os.path.join(agent_dir, "weights.pth")
    torch.save(q_online.state_dict(), weights_path)
    logger.info("Training finished.")
    logger.info("Model saved to agent/weights.pth")

    return episode_returns, training_losses


if __name__ == "__main__":
    returns, losses = train(num_episodes=EPISODES, device="cuda")
    plot_training(returns, losses)
