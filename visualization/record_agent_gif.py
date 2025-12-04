#!/usr/bin/env python3
"""
Record an MP4 video of a trained agent playing one episode.

Usage:
python3 record_agent_video.py \
    --track 2 \
    --load_path Training/track3_dqn/odevzdany_agent1 \
    --video_name car_track3.mp4 \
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


class EvalWrapper(gym.Wrapper):
    """Gym style wrapper for evaluation and rendering."""
    def __init__(self, env):
        super().__init__(env)
        self.ep_rews = []
        self.ep_rew = 0.0

    def reset(self, **kwargs):
        self.ep_rews.append(self.ep_rew)
        self.ep_rew = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.ep_rew += reward
        return obs, reward, done, truncated, info

    def render(self):
        return self.env.render()  # rgb_array


def record_video(track, load_path, video_name, fps=30, max_frames=1500, seed=42):
    render_mode = "rgb_array"

    # Base env
    env = gym.make(
        env_names[track // 2],
        continuous=False,
        render_mode=render_mode,
    )

    # Import interface module
    norm_path = os.path.normpath(load_path)
    module_name = norm_path.replace(os.sep, ".") + ".interface"
    interface = importlib.import_module(module_name)

    # Load policy
    policy = interface.Policy()
    weights_path = os.path.join(load_path, "weights.pth")
    policy.load(weights_path)

    env.reset(seed=seed)
    eval_env = EvalWrapper(env)
    env = interface.EnvironmentWrapper(eval_env)

    # Run one episode and stream frames into a video writer
    obs, info = env.reset()
    done = False
    truncated = False

    # First frame (to get shape)
    first_frame = eval_env.render()
    if first_frame is None:
        raise RuntimeError("render() returned None; check render_mode='rgb_array'.")

    frame = np.asarray(first_frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    # Prepare output path (same folder as weights)
    load_path = Path(load_path)
    load_path.mkdir(parents=True, exist_ok=True)
    video_path = load_path / video_name

    # Open video writer
    writer = imageio.get_writer(
        video_path,
        fps=fps,
        codec="libx264",  # needs imageio-ffmpeg
        quality=8,
    )

    # Run one or more episodes and stream frames into a video writer
    num_episodes = 5 if env_names[track // 2] == "LunarLander-v3" else 1

    total_frames = 0
    try:
        for ep in range(num_episodes):
            obs, info = env.reset()
            done = False
            truncated = False

            # First frame for this episode
            first_frame = eval_env.render()
            if first_frame is None:
                raise RuntimeError("render() returned None; check render_mode='rgb_array'.")

            frame = np.asarray(first_frame)
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)

            writer.append_data(frame)
            total_frames += 1

            while not (done or truncated) and total_frames < max_frames:
                action = policy.act(obs)
                obs, reward, done, truncated, info = env.step(action)

                frame = eval_env.render()
                if frame is None:
                    break

                frame = np.asarray(frame)
                if frame.dtype != np.uint8:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)

                writer.append_data(frame)
                total_frames += 1

            if total_frames >= max_frames:
                break
    finally:
        writer.close()

    # Clean up dummy 0.0 return
    if eval_env.ep_rews and eval_env.ep_rews[0] == 0.0:
        eval_env.ep_rews = eval_env.ep_rews[1:]

    print(f"Saved video with up to {max_frames} frames to: {video_path}")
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
        help="Path to submission folder (with interface.py and weights.pth)",
    )
    parser.add_argument(
        "--video_name",
        type=str,
        default="agent_run.mp4",
        help="Video file name (will be saved in load_path)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target FPS for the video",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=1500,
        help="Maximum number of frames to record",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Environment seed",
    )

    args = parser.parse_args()

    record_video(
        track=args.track,
        load_path=args.load_path,
        video_name=args.video_name,
        fps=args.fps,
        max_frames=args.max_frames,
        seed=args.seed,
    )
