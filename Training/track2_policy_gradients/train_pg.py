"""
Training script skeleton for a policy-gradient agent (REINFORCE with value baseline)
on the LunarLander-v3 environment.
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
LR_POLICY = 1e-4          # learning rate for Policy network
EPISODES = 10_000     # total number of training episodes
SEED = 42           # random seed (optional, can be changed)
LR_VALUE = 1e-3     # learning rate for Value network

# --------------------------------------------------------------------------
# Logging and plotting
# --------------------------------------------------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(script_dir, "logs")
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


def plot_training(episode_returns, training_losses, policy_losses, value_losses, out_dir="plots"):
    """
    Plot episode returns and training losses and save them to files.
    """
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

    # 2) policy losses
    if len(policy_losses) > 0:
        plt.figure()
        plt.plot(policy_losses, label="Policy loss")
        plt.xlabel("Update step")
        plt.ylabel("Policy loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "policy_losses.png"))
        plt.close()

    # 2) value losses
    if len(value_losses) > 0:
        plt.figure()
        plt.plot(value_losses, label="Value loss")
        plt.xlabel("Update step")
        plt.ylabel("Value loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "value_losses.png"))
        plt.close()

    # Save returns and losses to CSV for later plotting
    returns_path = os.path.join(out_dir, f"dqn_{ts}_returns.csv")
    losses_path = os.path.join(out_dir, f"dqn_{ts}_losses.csv")
    policy_path = os.path.join(out_dir, f"dqn_{ts}_policy_losses.csv")
    value_path = os.path.join(out_dir, f"dqn_{ts}_value_losses.csv")

    np.savetxt(returns_path, np.array(episode_returns), delimiter=",", header="episode_return", comments="")
    if len(training_losses) > 0:
        np.savetxt(losses_path, np.array(training_losses), delimiter=",", header="loss", comments="")
    if len(policy_losses) > 0:
        np.savetxt(policy_path, np.array(policy_losses), delimiter=",", header="policy_loss", comments="")
    if len(value_losses) > 0:
        np.savetxt(value_path, np.array(value_losses), delimiter=",", header="value_loss", comments="")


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

    return action.item(), log_prob.squeeze(0)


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

    for r in reversed(rewards):      # from t = T-1 to 0
        G = r + gamma * G            # G ← r_(t) + γ · G
        returns.append(G)

    returns.reverse()
    return torch.tensor(returns, dtype=torch.float32)


def train(num_episodes: int = EPISODES,
          device: str = "cpu"):
    """
    Train a policy-gradient agent on LunarLander-v3 using REINFORCE with
    a value baseline.

-----------------------------------------------------------------------------------
    Algorithm REINFORCE with baseline from slides:
    Input:
        Black-box MDP M = (S, A, p,r),
        policy parametrization π_θ,
        value parametrization V_η,
        learning rates α_π, α_V for the two approximators

    Output: Approximation πθ of π*

    repeat
        s0 ∼ initial distribution;
        generate episode τ = s0, a0,r1,s1, a1,r2,s2, a2,r3,s3, . . . ,rT ,sT using πθ;
        G ← 0;
        for t = T − 1 to 0 do
            G ← r_(t+1) + γ · G;
            η ← η + α_V · [ G − Vη(st)] · ∇ηVη(st);
            θ ← θ + α_π · γ^t · [G − V_η(s_t)] · ∇_θ log π_θ(a_t|s_t)
    until timeout;
-----------------------------------------------------------------------------------

    in code:
    η = value_net
    θ = policy_net
    """
    env = make_env()
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n      # 4 discrete actions

    device = torch.device(device)

    policy_net = PolicyNet(obs_dim=obs_dim, n_actions=n_actions).to(device)
    value_net = ValueNet(obs_dim=obs_dim).to(device)

    optimizer_policy = torch.optim.Adam(
        policy_net.parameters(),
        lr=LR_POLICY,
    )
    
    optimizer_value = torch.optim.Adam(
        value_net.parameters(),
        lr=LR_VALUE,
    )


    training_losses = []
    policy_training_losses = []
    value_training_losses = []
    episode_returns = []

    logger.info("Starting training...")
    logger.info("---------------Parameters---------------")
    logger.info(f"Learning rate policy net: {LR_POLICY}")
    logger.info(f"Learning rate value net: {LR_VALUE}")
    logger.info(f"Gamma: {GAMMA}")
    logger.info(f"Device: {device}")
    logger.info("---------------------------------------")

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False

        episode_rewards = []
        log_probs = []
        values = []

        # 1) generate episode

        while not done:
            # interact with the environment until the episode is done
            value = value_net(obs.to(device))
            values.append(value)

            # select action and see the result
            action, log_prob = select_action(policy_net, obs.to(device))
            next_obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated

            episode_rewards.append(reward)
            log_probs.append(log_prob)

            obs = next_obs
        # episode finished

        total_return = sum(episode_rewards)
        episode_returns.append(total_return)
        # 2) G
        # t = T-1 down to 0
        # G ← r_(t) + γ · G
        G_t = compute_returns(episode_rewards, GAMMA).to(device)
        # G_t = (G_t - G_t.mean()) / (G_t.std() + 1e-8)

        # 3) compute losses and gradients
        # η ← η + α_V · [ G − Vη(st)] · ∇ηVη(st);
        # θ ← θ + α_π · γ^t · [G − V_η(s_t)] · ∇_θ log π_θ(a_t|s_t)

        values_t = torch.stack(values).to(device).squeeze(-1)  # (T,)
        log_probs_t = torch.stack(log_probs).to(device)  # (T,)

        # 3) Advantages A_t = G_t - V(s_t)
        advantages = G_t - values_t.detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 4) Losses (sum over t == loop over t)
        # discounts = GAMMA ** torch.arange(len(advantages), device=device)
        # this is aready done in compute_returns, now we discount twice
        policy_loss = -(log_probs_t * advantages).sum()
        
        value_loss = torch.nn.functional.mse_loss(values_t, G_t)
        loss = policy_loss + value_loss

        # 5) Gradient step

        # Update policy network
        optimizer_policy.zero_grad()
        policy_loss.backward()
        # Clip gradiants
        torch.nn.utils.clip_grad_norm_(
            policy_net.parameters(),
            max_norm=2.0
        )
        optimizer_policy.step()
        
        # Update value network
        optimizer_value.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            value_net.parameters(), 
            max_norm=0.5)
        optimizer_value.step()

        training_losses.append(loss.item())
        policy_training_losses.append(policy_loss.item())
        value_training_losses.append(value_loss.item())
        
        
        if (episode + 1) % 20 == 0:
            with torch.no_grad():
                print(f"Ep {episode+1} | Return {total_return:.1f} | "
                    f"Adv mean {advantages.mean().item():.3f} std {advantages.std().item():.3f} | "
                    f"Policy loss {policy_loss.item():.3f} | Value loss {value_loss.item():.3f}")
            # print grad norms for policy
            total_gnorm = 0.0
            for p in policy_net.parameters():
                if p.grad is not None:
                    total_gnorm += p.grad.norm().item() ** 2
            total_gnorm = total_gnorm ** 0.5
            print(f"Policy grad norm: {total_gnorm:.3f}")
            print("Value min/max:", values_t.min().item(), values_t.max().item())

        ep_info = info.get("episode")
        if ep_info is not None:
            logger.info(f"Episode {episode + 1}/{num_episodes} finished, return= {ep_info['r']:.2f}")

    env.close()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    agent_dir = os.path.join(script_dir, "agent")
    os.makedirs(agent_dir, exist_ok=True)
    weights_path = os.path.join(agent_dir, "weights.pth")
    torch.save(policy_net.state_dict(), weights_path)

    logger.info("Training finished.")
    logger.info(f"Model saved to {weights_path}")

    return episode_returns, training_losses, policy_training_losses, value_training_losses


if __name__ == "__main__":
    returns, losses, policy_losses, value_losses = train(num_episodes=EPISODES)
    plot_training(returns, losses, policy_losses, value_losses)
