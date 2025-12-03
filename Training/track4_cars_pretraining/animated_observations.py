#!/usr/bin/env python3
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

# Optional: decode discrete actions for CarRacing-v3 (continuous=False)
ACTION_MEANINGS = {
    0: "noop",
    1: "right",
    2: "left",
    3: "gas",
    4: "brake",
}

def infer_episodes_from_dones(dones: np.ndarray) -> np.ndarray:
    """Turn a dones array into episode IDs 0,1,2,..."""
    episodes = np.zeros_like(dones, dtype=np.int32)
    ep_id = 0
    for i, d in enumerate(dones):
        episodes[i] = ep_id   # assign current episode
        if d:                 # then advance for the *next* step
            ep_id += 1
    return episodes

def load_data(path):
    data = np.load(path)
    obs = data["obs"]          # (N, 4, H, W)
    actions = data["actions"]  # (N,)
    rewards = data["rewards"]  # (N,)
    dones = data["dones"]      # (N,)

    if "episodes" in data.files:
        episodes = data["episodes"]
    else:
        episodes = infer_episodes_from_dones(dones)

    return obs, actions, rewards, dones,episodes



def visualize_npz_animation(path: str, episode: int | None, fps: float):
    obs, actions, rewards, dones,episodes = load_data(path)

    print(f"Loaded: {path}")
    print(f"Total steps: {len(obs)}")
    print(f"Episodes in file: {episodes.min()} .. {episodes.max()}")

    if episode is not None:
        if episode < episodes.min() or episode > episodes.max():
            raise ValueError(
                f"Episode {episode} not in data (have {episodes.min()}..{episodes.max()})"
            )
        mask = episodes == episode
        idxs = np.where(mask)[0]
        print(f"Playing episode {episode} with {len(idxs)} steps.")
    else:
        idxs = np.arange(len(obs))
        print(f"Playing all steps ({len(idxs)}).")

    if len(idxs) == 0:
        print("No steps selected — nothing to visualize.")
        return

    # Setup figure
    plt.ion()
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("CarRacing data viewer (animation)")

    # initialize image
    first_idx = idxs[0]
    first_img = obs[first_idx]  # (96, 96, 3)
    im = ax.imshow(first_img.astype(np.uint8))
    ax.axis("off")


    delay = 1.0 / fps if fps > 0 else 0.01
    for step_i, idx in enumerate(idxs):
        frame = obs[idx]  # (96, 96, 3)
        action = int(actions[idx])
        reward = float(rewards[idx])
        done = bool(dones[idx])
        ep = int(episodes[idx])

        img = frame  # or: frame.mean(-1) for grayscale
        im.set_data(img)

        action_name = ACTION_MEANINGS.get(action, str(action))
        title = (
            f"Episode {ep}, step {step_i + 1}/{len(idxs)}  idx={idx}\n"
            f"action: {action} ({action_name}), reward: {reward:.3f}, done: {done}"
        )
        ax.set_title(title)

        plt.draw()
        plt.pause(delay)

        # Also log to console if you want
        print(
            f"[ep {ep}] step {step_i + 1}/{len(idxs)} "
            f"idx={idx} action={action} ({action_name}) "
            f"reward={reward:.3f} done={done}"
        )

    print("Animation finished.")
    plt.ioff()
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Play collected .npz CarRacing data as an animation."
    )
    parser.add_argument(
        "--npz_path",
        help="Path to .npz file (e.g. car_agent_data.npz)",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="If set, only play this episode index.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Frames per second for the animation (default: 15).",
    )
    args = parser.parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, args.npz_path)

    if not os.path.isfile(path):
        raise SystemExit(f"File not found: {path}")

    visualize_npz_animation(path, episode=args.episode, fps=args.fps)


if __name__ == "__main__":
    main()
