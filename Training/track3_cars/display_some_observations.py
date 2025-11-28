import numpy as np
import matplotlib.pyplot as plt

data = np.load("Training/track3_cars/data/car_expert_data.npz")
obs = data["obs"]

N = obs.shape[0]
indices = [0, N // 3, 2 * N // 3, N - 1]
print("Indices:", indices)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))

for ax, idx in zip(axes.flat, indices):
    frame = obs[idx]

    # If shape is (3, 96, 96), convert to (96, 96, 3)
    if frame.ndim == 3 and frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))

    ax.imshow(frame)
    ax.set_title(f"obs[{idx}]")
    ax.axis("off")

plt.tight_layout()
plt.show()
