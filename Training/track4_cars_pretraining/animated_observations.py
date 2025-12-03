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
    obs = data["obs"]          # human: (N, 96, 96, 3), agent: (N, 4, 96, 96)
    actions = data["actions"]  # (N,)
    rewards = data["rewards"]  # (N,)
    dones = data["dones"]      # (N,)

    if "episodes" in data.files:
        episodes = data["episodes"]
    else:
        episodes = infer_episodes_from_dones(dones)

    return obs, actions, rewards, dones, episodes


def visualize_npz_animation(path: str, episode: int | None, fps: float):
    obs, actions, rewards, dones, episodes = load_data(path)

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

    # Detect obs format:
    #   human: (N, 96, 96, 3)
    #   agent: (N, 4, 96, 96)  -> stacked grayscale frames
    if obs.ndim != 4:
        raise ValueError(f"Expected obs to be 4D, got shape {obs.shape}")

    # Heuristic: stacked if channel dimension is at axis 1 with size 1 or 4
    is_stacked = obs.shape[1] in (1, 4)  # (N, 4, H, W)

    # Setup figure
    plt.ion()
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("CarRacing data viewer (animation)")

    first_idx = idxs[0]
    if is_stacked:
        # agent data: take last frame from stack -> (H, W)
        first_img = obs[first_idx][-1]  # (H, W)
        im = ax.imshow(first_img, cmap="gray", vmin=0, vmax=255)
    else:
        # human data: RGB -> (H, W, 3)
        first_img = obs[first_idx]      # (H, W, 3)
        im = ax.imshow(first_img.astype(np.uint8))

    ax.axis("off")

    delay = 1.0 / fps if fps > 0 else 0.01
    for step_i, idx in enumerate(idxs):
        if is_stacked:
            frame = obs[idx][-1]    # (H, W)
            img = frame
        else:
            frame = obs[idx]        # (H, W, 3)
            img = frame

        action = int(actions[idx])
        reward = float(rewards[idx])
        done = bool(dones[idx])
        ep = int(episodes[idx])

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
    obs = data["obs"]          # human: (N, 96, 96, 3), agent: (N, 4, 96, 96)
    actions = data["actions"]  # (N,)
    rewards = data["rewards"]  # (N,)
    dones = data["dones"]      # (N,)

    if "episodes" in data.files:
        episodes = data["episodes"]
    else:
        episodes = infer_episodes_from_dones(dones)

    return obs, actions, rewards, dones, episodes


def visualize_npz_animation(path: str, episode: int | None, fps: float):
    obs, actions, rewards, dones, episodes = load_data(path)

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

    # Detect obs format:
    #   human: (N, 96, 96, 3)
    #   agent: (N, 4, 96, 96)  -> stacked grayscale frames
    if obs.ndim != 4:
        raise ValueError(f"Expected obs to be 4D, got shape {obs.shape}")

    # Heuristic: stacked if channel dimension is at axis 1 with size 1 or 4
    is_stacked = obs.shape[1] in (1, 4)  # (N, 4, H, W)

    # Setup figure
    plt.ion()
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title("CarRacing data viewer (animation)")

    first_idx = idxs[0]
    if is_stacked:
        # agent data: take last frame from stack -> (H, W)
        first_img = obs[first_idx][-1]  # (H, W)
        im = ax.imshow(first_img, cmap="gray", vmin=0, vmax=255)
    else:
        # human data: RGB -> (H, W, 3)
        first_img = obs[first_idx]      # (H, W, 3)
        im = ax.imshow(first_img.astype(np.uint8))

    ax.axis("off")

    delay = 1.0 / fps if fps > 0 else 0.01
    for step_i, idx in enumerate(idxs):
        if is_stacked:
            frame = obs[idx][-1]    # (H, W)
            img = frame
        else:
            frame = obs[idx]        # (H, W, 3)
            img = frame

        action = int(actions[idx])
        reward = float(rewards[idx])
        done = bool(dones[idx])
        ep = int(episodes[idx])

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
