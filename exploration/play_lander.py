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

# This function is called every step
def debug_callback(obs_t, obs_tp1, action, rew, terminated, truncated, info):
    # obs_tp1 is the *new* observation after taking `action`
    x = obs_tp1[0]
    y = obs_tp1[1]
    print(f"x = {x:.3f}, y = {y:.3f}, reward = {rew:.2f}")
    # play() doesn't use the return value unless you plug it into PlayPlot,
    # but it's safe to return something simple:
    return [rew]

play(
    env,
    keys_to_action=keys_to_action,
    fps=20,
    callback=debug_callback,   # <-- here is where the prints come from
)
