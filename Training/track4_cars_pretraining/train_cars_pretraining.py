"""
Training script skeleton for a policy-gradient agent (REINFORCE with value baseline)
on the LunarLander-v3 environment.
"""
"""
Training script for a DQN agent on CarRacing-v3 environment.
Change the hyperparameters below.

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
POLYAK_AVG = 0.001
BUFFER_TRESHOLD = 1_000  # Only start learning when we have enough data (steps)
BUFFER_CAPACITY = 100_000  # When reach capacity, overwrite old data
MINIBATCH_SIZE = 64  # Minibatch size for each gradient step
GAMMA = 0.99  # Gamma parameter for target update
LR = 1e-4  # Learning rate for the ADAM optimizer
EPSILON = 0.1  # Parameter for epsilon-greedy exploration
EPS_MIN = 0.01  # Minimal value for epsilon
EPS_DECAY = 0.9999  # Decay rate for exponential decay

EPISODES =300
SKIP_FRAMES_AT_START = 50   # skip the zoom in frames

# --------------------------------------------------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(script_dir, "logs")

BC_AGENT_DIR = os.path.join(script_dir, "behavior_cloned_agent")
BC_AGENT_WEIGHTS = os.path.join(BC_AGENT_DIR, "bc_weights_human.pth")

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
        self.dones = np.zeros(capacity,dtype=np.float32)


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

    Epsilon-greedy policy
    ----------------------
    The reason of epsilon-greedy is to balance exploration and exploitation

    Choose the action (t):
    - max Q_a with probability 1 - epsilon
    - random action with probability epsilon

    This is done by sampling u ~ U(0,1) from uniform distribution

    """

    # sample u ~ U(0,1)
    u = np.random.rand()

    if u < epsilon:
        return np.random.randint(low=0, high=n_actions)
    else:
        with torch.no_grad():
            # observed_state: (3,96,96) -> add batch
            if observed_state.dim() == 3:
                obs_batch = observed_state.unsqueeze(0)
            else:
                obs_batch = observed_state

            # normalize to [0,1] like in optimize_step
            obs_batch = obs_batch / 255.0

            q_values = q_net(obs_batch)
            chosen_action = q_values.argmax(dim=1).item()
        return chosen_action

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
    # actions are currently [a1, a2, a3, ..., an]
    # actions.unsqueeze(1)  ->  [[a1], [a2], [a3], ..., [an]]
    # .gather computes the value for each state-action pair from the minibatch
    # now the form is [[q1], [q2], ..., [qn]]
    # .squeeze(1)  ->  [q1, q2, ..., qn]
    q_values = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

    # Compute the update target
    # target = r + \gamma * max {b \in A(state)} Q(next_state, argmax Q(s, a, \theta), \theta^)
    # argmax Q (s, a, \theta) = a' -  best action from main network
    # max {b \in A(state)} Q(next_state, a', \theta^) = q -  fed into the target network and q-value of best action (a') is selected
    # = r + \gamma * q
    # if the next state is terminal, the target is set to reward only
    #
    # (Uses torch.no_grad() to reduce memory consumption)
    with torch.no_grad():
        # Choose best action for each next_state
        q_values_next = q_online(next_states_t)
        next_actions_best = q_values_next.argmax(dim=1)

        # Q values of target network
        q_values_next_target = q_target(next_states_t)
        q_values_next_target = q_values_next_target.gather(1, next_actions_best.unsqueeze(1)).squeeze(1)

        # Computation of the update target
        # (1 - done) - if the next state is terminal the target is only the reward
        target = rewards_t + gamma * q_values_next_target * (1 - done_t)

    # Computes the mean square error (MSE) : (target - q_values)^2
    loss_fun = torch.nn.functional.mse_loss(q_values, target)

    # Reset
    optimizer.zero_grad()
    # Compute gradients - get the GRAD L(\theta, e)
    loss_fun.backward()
    # One step of gradient descent - average of gradients of samples from the minibatch
    optimizer.step()

    return loss_fun.item()


def train(num_episodes: int = 500, device: str = "cpu"):
    """
    Train a DQN agent on CarRacing-v3 environment.
    """
    env = make_env()
    n_actions = env.action_space.n  # 5 discrete actions

    device = torch.device(device)

    in_channels = 4
    q_online = ConvDQNNet(n_actions, in_channels=in_channels).to(device)
    q_target = ConvDQNNet(n_actions, in_channels=in_channels).to(device)

    # ------------------------------------------------------
    # 1) Try to load behaviour-cloned agent as initialisation
    # ------------------------------------------------------
    bc_path = BC_AGENT_WEIGHTS
    if os.path.exists(bc_path):
        state_dict = torch.load(bc_path, map_location=device)
        missing, unexpected = q_online.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded BC weights from {bc_path}")
        if missing:
            logger.info(f"Missing keys when loading BC weights: {missing}")
        if unexpected:
            logger.info(f"Unexpected keys when loading BC weights: {unexpected}")
    else:
        logger.info(f"No BC weights found at {bc_path}, training from scratch.")

    # After loading BC weights into q_online, sync target network
    q_target.load_state_dict(q_online.state_dict())

    optimizer = torch.optim.Adam(q_online.parameters(), lr=LR)

    # this stores the transitions so we can sample from them during learning
    obs_shape = (in_channels, 96, 96)  # (4, 96, 96)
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
    logger.info("---------------------------------------")

    for episode in range(num_episodes):
        obs, info = env.reset()
        frame = preprocess_obs(obs)  # (1, 96, 96)
        state = frame_stack.reset(frame)  # (4, 96, 96)

        done = False
        episode_return = 0.0
        steps_in_episode = 0

        while not done:
            global_step += 1
            steps_in_episode += 1

            # state is numpy (3,96,96); convert to tensor for action selection
            state_tensor = torch.as_tensor(state, device=device, dtype=torch.float32)

            action = epsilon_greedy_action(q_online, state_tensor, epsilon, n_actions)

            next_obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            episode_return += float(reward)

            next_frame = preprocess_obs(next_obs)  # (1, 96, 96)
            next_state = frame_stack.step(next_frame)  # (4, 96, 96)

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
                if len(replay)==BUFFER_TRESHOLD:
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

        # Example: print last episode returns tracked by the wrapper
        ep_info = info.get("episode")
        if ep_info is not None:
            logger.info(f"Episode {episode + 1}/{num_episodes} finished, return= {ep_info['r']:.2f}")
            logger.debug(f"full info: {info}")
        else:
            logger.info(f"Episode {episode + 1}/{num_episodes} finished.")

    env.close()

    # Save final trained weights for interface.py
    script_dir = os.path.dirname(os.path.abspath(__file__))
    agent_dir = os.path.join(script_dir, "agent_improved_bc")

    os.makedirs(agent_dir, exist_ok=True)
    weights_path = os.path.join(agent_dir, "weights.pth")
    torch.save(q_online.state_dict(), weights_path)
    logger.info("Training finished.")
    logger.info(f"Model saved to {weights_path}")

    return episode_returns, training_losses


if __name__ == "__main__":
    returns, losses = train(num_episodes=EPISODES, device="cuda")
    plot_training(returns, losses)
