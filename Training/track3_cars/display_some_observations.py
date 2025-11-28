import numpy as np
import matplotlib.pyplot as plt

data = np.load("Training/track3_cars/data/car_expert_data.npz")
obs = data["obs"]
grayscale = False

N = obs.shape[0]
indices = [0, N // 3, 2 * N // 3, N - 1]
print("Indices:", indices)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))

for ax, idx in zip(axes.flat, indices):
    frame = obs[idx]

    # If shape is (3, 96, 96), convert to (96, 96, 3)
    if frame.ndim == 3 and frame.shape[0] == 3:
        frame = np.transpose(frame, (1, 2, 0))
    print("Frame shape at idx", idx, ":", frame.shape)
    if(grayscale):
        frame_gray = np.dot(frame[..., :3], [1/3, 1/3, 1/3])  # Convert to grayscale
        ax.imshow(frame_gray, cmap="gray")
    else:
        ax.imshow(frame, interpolation="nearest")
    ax.set_title(f"obs[{idx}]")
    ax.axis("off")

plt.tight_layout()
if(grayscale):
    name = "car_random_observations_grayscale.png"
else:
    name = "car_random_observations.png"
#plt.savefig(f"Training/track3_cars/{name}")
plt.show()