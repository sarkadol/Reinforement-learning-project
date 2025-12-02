# car_saliency.py
import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.wrappers import TimeLimit, RecordEpisodeStatistics

# ---------------------------------------------------------------------
# Make project root importable so "Training.*" works from visualization/
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # root/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_env(seed: int | None = None):
    env = gym.make("CarRacing-v3", continuous=False, render_mode=None)

    env = TimeLimit(env=env, max_episode_steps=1000)
    env = RecordEpisodeStatistics(env=env, stats_key="episode", buffer_length=10)

    if seed is not None:
        env.reset(seed=seed)

    return env


def compute_saliency(policy, state_np: np.ndarray, thr: float = 0.4) -> np.ndarray:
    """
    state_np: (4, 96, 96) uint8 stacked grayscale
    returns: (96, 96) saliency map normalized to [0,1]
    """
    device = policy.device

    # (1, C, H, W), float32 in [0,1]
    state_t = torch.as_tensor(state_np, device=device, dtype=torch.float32) / 255.0
    state_t = state_t.unsqueeze(0)  # add batch
    state_t.requires_grad_(True)

    # Q-values and chosen action
    q_values = policy.net(state_t)                  # (1, num_actions)
    action = q_values.argmax(dim=1, keepdim=True)   # (1, 1)
    q_taken = q_values.gather(1, action).squeeze()  # scalar

    # Backprop from Q(s, a*)
    policy.net.zero_grad()
    if state_t.grad is not None:
        state_t.grad.zero_()
    q_taken.backward()

    # Gradient w.r.t. input
    grad = state_t.grad.detach()  # (1, C, 96, 96)

    # Aggregate over channels: max-abs
    saliency = grad.abs().max(dim=1)[0].squeeze(0)  # (96, 96)
    saliency = saliency.cpu().numpy()

    # Normalize to [0,1] for visualization
    saliency -= saliency.min()
    if saliency.max() > 0:
        saliency /= saliency.max()

    # Threshold to keep only most important pixels
    saliency[saliency < thr] = 0.0

    return saliency


def main(load_path: str, num_frames: int = 20, device: str = "cuda", thr: float = 0.4):
    """
    Visualize saliency for a trained CarRacing agent.

    Args:
        load_path: Path to agent dir with interface.py and weights.pth,
                   e.g. Training/track3_cars/odevzdany_agent
    """
    # ----------------------------------------------------------
    # Dynamic import of interface relative to the agent directory
    # ----------------------------------------------------------
    norm_path = os.path.normpath(load_path)  # handle Windows backslashes
    module_name = norm_path.replace(os.sep, ".") + ".interface"
    interface = importlib.import_module(module_name)

    # Instantiate policy & load weights from that directory
    policy = interface.Policy(device=device)
    weights_path = os.path.join(load_path, "weights.pth")
    policy.load(weights_path)

    # Get helpers from interface
    preprocess_obs = interface.preprocess_obs
    FrameStack = interface.FrameStack

    # Environment + framestack setup
    env = make_env()
    framestack = FrameStack(k=policy.in_channels)

    obs, info = env.reset(seed=0)
    frame = preprocess_obs(obs)            # (1,96,96)
    state = framestack.reset(frame)        # (4,96,96)

    plt.ion()

    for t in range(num_frames):
        # Compute saliency for current state
        sal = compute_saliency(policy, state, thr=thr)

        # Choose action as usual
        with torch.no_grad():
            x = torch.as_tensor(state, device=policy.device, dtype=torch.float32) / 255.0
            x = x.unsqueeze(0)
            q_values = policy.net(x)
            action = int(q_values.argmax(dim=1).item())

        # Step env
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        next_frame = preprocess_obs(next_obs)
        state = framestack.step(next_frame)

        # For display, take last frame in stack as background
        last_frame = state[-1]  # (96,96), uint8

        # Plot: grayscale frame + saliency overlay, side by side
        plt.clf()

        plt.subplot(1, 2, 1)
        plt.title(f"Frame t={t}, action={action}")
        plt.imshow(last_frame, cmap="gray", vmin=0, vmax=255)
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title("Saliency (what Q cares about)")
        plt.imshow(last_frame, cmap="gray", vmin=0, vmax=255)
        plt.imshow(sal, cmap="hot", alpha=0.6)  # heatmap overlay
        plt.axis("off")

        plt.pause(0.001)

        if done:
            break

    plt.ioff()
    plt.show()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--load_path",
        type=str,
        required=True,
        help="Path to agent directory containing interface.py and weights.pth "
             "(e.g. Training/track3_cars/odevzdany_agent)",
    )
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--thr", type=float, default=0.4,
                        help="Threshold in [0,1] for masking low saliency values")
    args = parser.parse_args()

    main(args.load_path, num_frames=args.frames, device=args.device, thr=args.thr)
