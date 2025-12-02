import gymnasium as gym
from gymnasium.utils.play import play

# Actions for LunarLander-v3 (discrete):
# 0: do nothing
# 1: fire left orientation engine
# 2: fire main engine
# 3: fire right orientation engine

keys_to_action = {
    (ord('a'),): 1,         # A = left engine
    (ord('w'),): 2,         # W = main engine (up)
    (ord('d'),): 3,         # D = right engine

    # optional combos: still must be non-empty tuples
    (ord('a'), ord('w')): 2,
    (ord('d'), ord('w')): 2,
}

env = gym.make("LunarLander-v3", render_mode="rgb_array")

play(
    env,
    keys_to_action=keys_to_action,
    fps=20,
)
