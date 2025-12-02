"""
Modified eval.py so we can watch the trained agent play visually.

Run:
python3 watch_trained_agent.py --track 0 --load_path Training/track1_dqn/odevzdany_agent1 --render --fps 40
"""
import gymnasium as gym
import importlib
import argparse
import numpy as np
import time  # NEW
import os
import sys
from pathlib import Path

env_names = ["LunarLander-v3", "CarRacing-v3"]

# ---------------------------------------------------------------------
# Make project root importable so "Training.*" works from any subfolder
# ---------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR

for candidate in [SCRIPT_DIR, *SCRIPT_DIR.parents]:
    if (candidate / "Training").is_dir():
        PROJECT_ROOT = candidate
        break

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class eval_wrapper(gym.Wrapper):
    """Gym style wrapper for evaluation."""
    def __init__(self, env):
        super().__init__(env)
        self.ep_rews = []
        self.ep_rew = 0

    def reset(self, **kwargs):
        self.ep_rews.append(self.ep_rew)
        self.ep_rew = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.ep_rew += reward
        return obs, reward, done, truncated, info

    def render(self):
        return self.env.render()


def run(track, load_path, n_eps, render=False, fps=60):
    # NOTE: render_mode is only set when render=True
    render_mode = "human" if render else None

    env = gym.make(
        env_names[track // 2],
        continuous=False,
        render_mode=render_mode
    )

    # --------- dynamic import using normalized path ----------
    norm_path = os.path.normpath(load_path)  # handle Windows / Linux separators
    module_name = norm_path.replace(os.sep, ".") + ".interface"
    interface = importlib.import_module(module_name)
    # ---------------------------------------------------------

    policy = interface.Policy()
    weights_path = load_path + "/weights.pth"
    policy.load(weights_path)

    env.reset(seed=42)
    eval_env = eval_wrapper(env)
    env = interface.EnvironmentWrapper(eval_env)

    step_delay = 1.0 / fps if render and fps > 0 else 0.0

    # run evaluation loop
    for ep in range(n_eps):
        obs, info = env.reset()
        done = False
        truncated = False
        while not (done or truncated):
            if render:
                eval_env.render()
                if step_delay:
                    time.sleep(step_delay)

            action = policy.act(obs)
            obs, reward, done, truncated, info = env.step(action)

    env.reset()

    return (
        np.mean(eval_env.ep_rews),
        np.median(eval_env.ep_rews),
        np.std(eval_env.ep_rews),
        np.max(eval_env.ep_rews),
        np.min(eval_env.ep_rews),
        interface.TEAM_NAME,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', type=int, required=True,
                        help="Track id: DQN=0, Policy gradients=1, Cars=2, Cars+Pretraining=3")
    parser.add_argument('--load_path', type=str, required=True,
                        help="Path to the submission folder")
    parser.add_argument('--eps', type=int, default=10,
                        help="Number of evaluation episodes")
    parser.add_argument('--results_path', type=str, default="results.csv",
                        help="Path to the CSV file to store results")

    # NEW:
    parser.add_argument('--render', action='store_true',
                        help="Render the episodes visually")
    parser.add_argument('--fps', type=float, default=60.0,
                        help="Approximate FPS when rendering")

    args = parser.parse_args()
    mean, median, std, max_val, min_val, team_name = run(
        args.track, args.load_path, args.eps,
        render=args.render, fps=args.fps
    )
