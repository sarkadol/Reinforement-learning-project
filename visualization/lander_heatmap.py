# visualize_lander.py / lander_heatmap.py
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

# --- add project root to sys.path so "Training" can be imported ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # one level up from /visualization
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from Training.track1_dqn.train_dqn import DQNNet, make_env  # reuse your code

DEVICE = torch.device("cpu")  # GPU not needed for visualization


def load_trained_agent(weights_path="odevzdany_agent1/weights.pth", device=DEVICE):
    """Load trained Q-network and env."""
    env = make_env()
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    q_net = DQNNet(obs_dim, n_actions).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    q_net.load_state_dict(state_dict)
    q_net.eval()
    return q_net, env


def plot_state_value_heatmap(q_net,
                             x_range=(-1, 1),
                             y_range=(0.0, 1.5),
                             grid_size=80,
                             device=DEVICE,
                             draw_pad=True,
                             pad_half_width=0.1,
                             pad_height=0.05,
                             save_path=None
                             ):
    """
    Plot V(s) = max_a Q(s,a) as a function of (x, y),
    with other state dims fixed to 0.
    """
    xs = np.linspace(x_range[0], x_range[1], grid_size)
    ys = np.linspace(y_range[0], y_range[1], grid_size)

    values = np.zeros((grid_size, grid_size), dtype=np.float32)

    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            # Build an 8D state: [x, y, vx, vy, angle, angular_vel, leg1, leg2]
            s = np.zeros(8, dtype=np.float32)
            s[0] = x
            s[1] = y
            # Other dims = 0 is a simple, reasonable slice

            with torch.no_grad():
                s_t = torch.from_numpy(s).unsqueeze(0).to(device)  # (1, 8)
                q = q_net(s_t)           # (1, n_actions)
                v = q.max(dim=1)[0].item()

            # j is y-index; we flip so origin='lower' works as expected
            values[grid_size - 1 - j, i] = v

    plt.figure(figsize=(6, 4))
    extent = [x_range[0], x_range[1], y_range[0], y_range[1]]
    im = plt.imshow(values,
                    extent=extent,
                    origin='lower',
                    aspect='equal')
    plt.colorbar(im, label="V(s) = max_a Q(s,a)")
    plt.xlabel("x position")
    plt.ylabel("y position")
    plt.title("State-value heatmap V(x, y)")

    if draw_pad:
        pad_x_left = -pad_half_width
        pad_x_right = pad_half_width
        pad_y_bottom = 0.0
        pad_y_top = pad_height

        # filled rectangle for pad
        plt.fill_between(
            [pad_x_left, pad_x_right],
            [pad_y_bottom, pad_y_bottom],
            [pad_y_top, pad_y_top],
            color="black",
            alpha=0.6,
            edgecolor="black",
            linewidth=1.5,
        )

    if save_path is not None:
        plt.savefig(save_path, dpi=200)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize trained Lander agent")
    parser.add_argument("--track", type=int, default=1, help="track id (kept for compatibility)")
    parser.add_argument("--load_path", type=str, default=None, help="path to weights file or directory containing weights.pth")
    args = parser.parse_args()

    if args.load_path is None:
        script_dir = Path(__file__).resolve().parent
        weights_path = script_dir / "odevzdany_agent1" / "weights.pth"
    else:
        p = Path(args.load_path)
        weights_path = p / "weights.pth" if p.is_dir() else p

    q_net, env = load_trained_agent(weights_path=str(weights_path))

    agent_dir = Path(weights_path).parent
    save_path = agent_dir / "lander_value_heatmap.png"

    plot_state_value_heatmap(q_net, save_path=str(save_path))
    print(f"Heatmap saved to: {save_path}")
