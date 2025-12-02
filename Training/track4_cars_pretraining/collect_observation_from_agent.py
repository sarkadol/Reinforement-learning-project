import argparse
import os

import gymnasium as gym
import numpy as np

# If this code lives in the same file as ConvDQNNet / EnvironmentWrapper / Policy,
# you don't need the next import. If you put it into a *separate* file,
# uncomment and adjust this import:
from agent.interface import EnvironmentWrapper, Policy



def collect_observations_from_agent(
    weights_path: str,
    episodes: int = 10,
    output_name: str = "car_agent_data.npz",
    render: bool = False,
):
    """
    Run CarRacing-v3 with your trained DQN policy and collect transitions.

    Saves a NPZ with:
        obs:      (N, 4, 96, 96) uint8  - stacked grayscale frames
        actions:  (N,) int64            - discrete actions 0..4
        rewards:  (N,) float32
        dones:    (N,) bool
        episodes: (N,) int32            - episode index for each step
    """
    render_mode = "human" if render else None

    # Base env: discrete CarRacing-v3
    base_env = gym.make("CarRacing-v3", render_mode=render_mode, continuous=False)

    # Wrap with your EnvironmentWrapper (frame stacking + grayscale)
    env = EnvironmentWrapper(base_env, k=4)

    # Load your trained policy
    policy = Policy()
    policy.load(weights_path)

    obs_buffer = []
    act_buffer = []
    rew_buffer = []
    done_buffer = []
    ep_idx_buffer = []

    total_steps = 0

    for ep in range(episodes):
        obs, info = env.reset()  # obs: (4, 96, 96) uint8
        done = False
        ep_return = 0.0
        ep_steps = 0

        while not done:
            # Agent picks action based on stacked frames
            action = policy.act(obs)  # int in {0,1,2,3,4}

            next_obs, reward, terminated, truncated, info = env.step(action)
            done_flag = bool(terminated or truncated)

            # Store *current* observation and action
            obs_buffer.append(obs.copy())
            act_buffer.append(action)
            rew_buffer.append(float(reward))
            done_buffer.append(done_flag)
            ep_idx_buffer.append(ep)

            obs = next_obs
            ep_return += reward
            ep_steps += 1
            total_steps += 1
            done = done_flag

        print(
            f"Episode {ep + 1}/{episodes}: return={ep_return:.2f}, steps={ep_steps}"
        )

    # Resolve data directory relative to this file
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    save_path = os.path.join(data_dir, output_name)

    obs_array = np.asarray(obs_buffer, dtype=np.uint8)      # (N, 4, 96, 96)
    actions_array = np.asarray(act_buffer, dtype=np.int64)  # (N,)
    rewards_array = np.asarray(rew_buffer, dtype=np.float32)
    dones_array = np.asarray(done_buffer, dtype=bool)
    episodes_array = np.asarray(ep_idx_buffer, dtype=np.int32)

    np.savez_compressed(
        save_path,
        obs=obs_array,
        actions=actions_array,
        rewards=rewards_array,
        dones=dones_array,
        episodes=episodes_array,
    )

    print(
        f"Saved {len(obs_array)} transitions from {episodes} episodes "
        f"to: {save_path}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Collect CarRacing-v3 observations from a trained agent."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to weights.pth (full path to the .pth file).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to record.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="car_agent_data.npz",
        help="Name of the NPZ file (stored under ./data).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment while collecting (slower).",
    )

    args = parser.parse_args()

    collect_observations_from_agent(
        weights_path=args.weights,
        episodes=args.episodes,
        output_name=args.output_name,
        render=args.render,
    )


if __name__ == "__main__":
    main()
