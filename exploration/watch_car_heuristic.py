#!/usr/bin/env python3
import time
import gymnasium as gym

# --- Settings ---
CONTINUOUS = False   # False = discrete, True = continuous controls
EPISODES = 5         # number of laps to watch
STEP_DELAY = 0   # slow down for visibility
# -----------------

def heuristic(env, obs):
    """
    Simple heuristic policy from the original CarRacing demo.
    Works for both continuous and discrete versions.
    """
    steer = 0.0
    gas = 0.0
    brake = 0.0
    # obs is an RGB array; the heuristic looks at the car direction and track edges
    # but since the original function is not public, we reuse env.unwrapped.heuristic
    try:
        return env.unwrapped.heuristic(obs)
    except AttributeError:
        # Fallback if Gymnasium hides it — use a safe default (go straight)
        if CONTINUOUS:
            return [0.0, 0.5, 0.0]  # steer, gas, brake
        else:
            return 3  # accelerate

# --- main ---
env = gym.make("CarRacing-v3", render_mode="human", continuous=CONTINUOUS)

for ep in range(1, EPISODES + 1):
    obs, info = env.reset()
    total_reward = 0.0
    while True:
        try:
            action = heuristic(env, obs)
        except TypeError:
            action = env.unwrapped.heuristic(env, obs)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if STEP_DELAY:
            time.sleep(STEP_DELAY)
        if terminated or truncated:
            print(f"Episode {ep} finished. Return = {total_reward:.1f}")
            break

print("Done watching car racing.")
time.sleep(1)
env.close()
