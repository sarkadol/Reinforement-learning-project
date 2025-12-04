#!/usr/bin/env python3
"""
Record a GIF of a trained agent playing an episode, using full-resolution frames
from the original Gymnasium environment (not the 96x96 preprocessed observations).

Usage example:

python3 record_agent_gif.py \
    --track 2 \
    --load_path Training/track3_dqn/my_agent \
    --gif_path assets/car_racing_agent.gif \
    --fps 30 \
    --max_frames 1500
"""

import gymnasium as gym
import importlib
import argparse
import numpy as np
import os
import sys
from pathlib import Path

import imageio.v2 as imageio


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
    """Gym style wrapper for evaluation and rendering."""
    def __init__(self, env):
        super().__init__(env)
        self.ep_rews = []
        self.ep_rew = 0.0

    def reset(self, **kwargs):
        # start a new episode, store previous return if any
        self.ep_rews.append(self.ep_rew)
        self.ep_rew = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.ep_rew += reward
        return obs, reward, done, truncated, info

    def render(self):
        # with render_mode="rgb_array", this returns an RGB numpy array
        return self.env.render()


def record_gif(track, load_path, gif_path, fps=30.0, max_frames=1500, seed=42):
    """
    Run exactly one episode and record frames into a GIF.

    - Observations for the agent go through the interface.EnvironmentWrapper.
    - Frames for the GIF are taken from the underlying full-resolution env via eval_wrapper.render().
    """

    # Important: use rgb_array so gym returns frames as arrays
    render_mode = "rgb_array"

    # Base env (LunarLander or CarRacing depending on track)
    env = gym.make(
        env_names[track // 2],
        continuous=False,
        render_mode=render_mode,
    )

    # --------- dynamic import using normalized path ----------
    norm_path = os.path.normpath(load_path)
    module_name = norm_path.replace(os.sep, ".") + ".interface"
    interface = importlib.import_module(module_name)
    # ---------------------------------------------------------

    # Load policy
    policy = interface.Policy()
    weights_path = os.path.join(load_path, "weights.pth")
    policy.load(weights_path)

    # Seed and wrap
    env.reset(seed=seed)
    eval_env = eval_wrapper(env)
    env = interface.EnvironmentWrapper(eval_env)

    frames = []

    # We will record exactly one episode
    obs, info = env.reset()
    done = False
    truncated = False

    # Render initial frame
    frame = eval_env.render()
    if frame is not None:
        frames.append(np.asarray(frame))

    # Rollout
    while not (done or truncated) and len(frames) < max_frames:
        action = policy.act(obs)
        obs, reward, done, truncated, info = env.step(action)

        frame = eval_env.render()
        if frame is not None:
            frames.append(np.asarray(frame))

    # Remove the very first dummy reward entry from eval_wrapper (if present)
    if eval_env.ep_rews and eval_env.ep_rews[0] == 0.0:
        eval_env.ep_rews = eval_env.ep_rews[1:]

    if not frames:
        raise RuntimeError("No frames captured; check render_mode and environment.")

    # Convert to uint8 just in case
    frames_uint8 = []
    for f in frames:
        if f.dtype != np.uint8:
            f = np.clip(f, 0, 255).astype(np.uint8)
        frames_uint8.append(f)

    # Ensure output directory exists
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    # duration is per-frame time in seconds
    duration = 1.0 / fps if fps > 0 else 1.0 / 30.0
    imageio.mimsave(gif_path, frames_uint8, duration=duration)

    print(f"Saved GIF with {len(frames_uint8)} frames to: {gif_path}")
    print(f"Episode return: {eval_env.ep_rews[-1] if eval_env.ep_rews else 'unknown'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--track",
        type=int,
        required=True,
        help="Track id: DQN=0, Policy gradients=1, Cars=2, Cars+Pretraining=3",
    )
    parser.add_argument(
        "--load_path",
        type=str,
        required=True,
        help="Path to the submission folder (containing interface.py and weights.pth)",
    )
    parser.add_argument(
        "--gif_path",
        type=str,
        default="assets/agent_run.gif",
        help="Where to save the resulting GIF",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Playback FPS for the GIF (controls per-frame duration)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=1500,
        help="Safety limit on frames to avoid huge GIFs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Environment seed",
    )

    args = parser.parse_args()

    record_gif(
        track=args.track,
        load_path=args.load_path,
        gif_path=args.gif_path,
        fps=args.fps,
        max_frames=args.max_frames,
        seed=args.seed,
    )
