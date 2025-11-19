import gymnasium as gym
from gymnasium.wrappers import TimeLimit, RecordEpisodeStatistics, ArrayConversion
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DQNNet(nn.Module):
    """
    Neural network that approximates Q(s,a) - Q value for each state-action pair.
    - input: observed state
    - outputs: Q-values for each action.
    """
    def __init__(self, observed_states_dimensions: int, n_actions: int):
        super().__init__()
        self.input_layer = nn.Linear(observed_states_dimensions, 128)
        self.hidden_layer1 = nn.ReLU()
        self.hidden_layer2 = nn.Linear(128, 128)
        self.hidden_layer3 = nn.ReLU()
        self.output_layer = nn.Linear(128, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        Returns Q-values for each action given the observed state x.
        """

        if x.dim() == 1:
            x = x.unsqueeze(0)

        x = self.input_layer(x)  # (batch_size, obs_dim) -> (batch_size, 128)
        x = self.hidden_layer1(x)  # ReLU
        x = self.hidden_layer2(x)  # (batch_size, 128)
        x = self.hidden_layer3(x)  # ReLU
        x = self.output_layer(x)  # (batch_size, n_actions)
        return x


class ReplayBuffer:
    def __init__(self, capacity: int, observed_state_dimensions: int):
        """
        A simple replay buffer to store transitions (s, a, r, s', done).
        """

        # if the max capacity is reached, we overwrite old data (tracked by position)
        self.capacity = capacity
        self.position = 0
        self.full_capacity_reached = False

        # The state is an 8-dimensional vector:
        # the coordinates of the lander in x & y,
        # its linear velocities in x & y,
        # its angle, its angular velocity,
        # and two booleans that represent whether each leg is in contact with the ground or not.
        self.observed_state_dimensions = observed_state_dimensions

        # arrays that store the transitions
        # one transition is (state, action, reward, next_state, done)
        self.states = np.zeros((capacity, observed_state_dimensions), dtype=np.float32)
        self.actions = np.zeros(capacity)
        self.rewards = np.zeros(capacity)
        self.next_states = np.zeros((capacity, observed_state_dimensions), dtype=np.float32)
        self.dones = np.zeros(capacity)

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

        i = np.random.randint(0, buffer_size,size=batch_size)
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



def make_env(seed: int | None = None):
    """
    Create the LunarLander-v3 environment with the same wrappers as in the homework.
    """
    env = gym.make("LunarLander-v3")
    # Limit max episode length
    env = TimeLimit(env=env, max_episode_steps=1000)
    # Have obs, rewards etc. as torch tensors instead of numpy
    env = ArrayConversion(env=env, env_xp=np, target_xp=torch)
    # Keep track of last 10 episode statistics
    env = RecordEpisodeStatistics(env=env, stats_key='episode', buffer_length=10)

    if seed is not None:
        env.reset(seed=seed)

    return env


def epsilon_greedy_action(q_net: DQNNet, observed_state: torch.Tensor,
                          epsilon: float, n_actions: int) -> int:
    """
    Return an action index (int) using epsilon-greedy rule.

    Possible actions for Lunar Lander:
    0: do nothing
    1: fire left orientation engine
    2: fire main engine
    3: fire right orientation engine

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

    if u < epsilon:        # return random action
        chosen_action = np.random.randint(low=0, high=n_actions) # random action in {0,1,2,3}
        return chosen_action

    else:                  # return greedy action from q_net
        with torch.no_grad():
            # ensure obs has a batch dimension: shape (1, obs_dim)
            if observed_state.dim() == 1:
                obs_batch = observed_state.unsqueeze(0)
            else:
                obs_batch = observed_state

            q_values = q_net(obs_batch)
            chosen_action = q_values.argmax(dim=1).item()
        return chosen_action

def optimize_step(q_online: DQNNet, q_target: DQNNet, replay: ReplayBuffer,
                  optimizer: torch.optim.Optimizer, batch_size: int,
                  gamma: float, device: torch.device):
    """
    One Double-DQN gradient step.

    TODO:
      - sample batch from replay
      - compute Q(s,a) from online net
      - compute Double DQN target with q_online & q_target
      - compute loss and optimizer.step()
    """
    pass


def train(num_episodes: int = 500, device: str = "cpu"):
    env = make_env()
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n # 4 discrete actions

    device = torch.device(device)

    q_online = DQNNet(obs_dim, n_actions).to(device)
    q_target = DQNNet(obs_dim, n_actions).to(device)
    q_target.load_state_dict(q_online.state_dict())

    optimizer = torch.optim.Adam(q_online.parameters(), lr=1e-3)

    # this stores the transitions so we can sample from them during learning
    replay = ReplayBuffer(capacity=100_000, observed_state_dimensions=obs_dim)

    epsilon = 1.0
    global_step = 0

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False

        while not done:
            global_step += 1

            # obs is already a torch tensor, thanks to ArrayConversion
            obs_tensor = obs.to(device).float()

            # choose action
            action = epsilon_greedy_action(q_online, obs_tensor, epsilon, n_actions)

            # take one step in environment (do the chosen action)
            next_obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated

            # Store transition into replay buffer
            replay.add(
                obs.cpu().numpy(),
                int(action),
                float(reward),
                next_obs.cpu().numpy(),
                done,
            )

            obs = next_obs

            # Only start learning when we have enough data
            if len(replay) >= 1000:
                optimize_step(q_online, q_target, replay, optimizer,
                              batch_size=64, gamma=0.99, device=device)
                # TODO: decay epsilon, update target network, logging, etc.

        # Example: print last episode returns tracked by the wrapper
        print(f"Episode {episode}, last returns: {env.stats['episode']['r']}")

    env.close()

    # Save final trained weights for interface.py
    torch.save(q_online.state_dict(), "agent/weights.pth")
