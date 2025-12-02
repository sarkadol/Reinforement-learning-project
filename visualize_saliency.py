# visualize_saliency.py
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from Training.track3_cars.odevzdany_agent.interface import Policy, preprocess_obs, FrameStack
from Training.track3_cars.train_cars import make_env  # uses same wrappers as in training


def compute_saliency(policy: Policy, state_np: np.ndarray, thr: float = 0.4) -> np.ndarray:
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
    q_values = policy.net(state_t)            # (1, 5)
    action = q_values.argmax(dim=1, keepdim=True)  # (1, 1)
    q_taken = q_values.gather(1, action).squeeze() # scalar

    # Backprop from Q(s, a*)
    policy.net.zero_grad()
    if state_t.grad is not None:
        state_t.grad.zero_()
    q_taken.backward()

    # Gradient w.r.t. input
    grad = state_t.grad.detach()  # (1, 4, 96, 96)

    # Aggregate over channels: max-abs is common
    saliency = grad.abs().max(dim=1)[0].squeeze(0)  # (96, 96)
    saliency = saliency.cpu().numpy()

    # Normalize to [0,1] for visualization
    saliency -= saliency.min()
    if saliency.max() > 0:
        saliency /= saliency.max()

    saliency[saliency < thr] = 0.0

    return saliency


def main(weights_path: str, num_frames: int = 20, device: str = "cuda"):
    # Load policy
    policy = Policy(device=device)
    policy.load(weights_path)

    # Create env + framestack identical to training
    env = make_env()
    framestack = FrameStack(k=policy.in_channels)

    obs, info = env.reset(seed=0)
    frame = preprocess_obs(obs)            # (1,96,96)
    state = framestack.reset(frame)        # (4,96,96)

    plt.ion()

    for t in range(num_frames):
        # Compute saliency for current state
        sal = compute_saliency(policy, state)

        # Choose action as usual
        with torch.no_grad():
            x = torch.as_tensor(state, device=policy.device, dtype=torch.float32) / 255.0
            x = x.unsqueeze(0)
            q_values = policy.net(x)
            action = int(q_values.argmax(dim=1).item())

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        next_frame = preprocess_obs(next_obs)
        state = framestack.step(next_frame)

        # For display, take the last frame in the stack as background
        last_frame = state[-1]  # (96,96), uint8

        # Plot: grayscale frame + saliency overlay
        plt.clf()
        plt.subplot(1, 2, 1)
        plt.title(f"Frame t={t}, action={action}")
        plt.imshow(last_frame, cmap="gray", vmin=0, vmax=255)
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.title("Saliency (what Q cares about)")
        plt.imshow(last_frame, cmap="gray", vmin=0, vmax=255)
        plt.imshow(sal, cmap="hot", alpha=0.6)  # overlay heatmap
        plt.axis("off")

        plt.pause(0.001)

        if done:
            break

    plt.ioff()
    plt.show()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to weights.pth (e.g. Training/track3_cars/agent/weights.pth)")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    main(args.weights, num_frames=args.frames, device=args.device)
