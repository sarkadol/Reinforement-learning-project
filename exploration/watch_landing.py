#!/usr/bin/env python3
# python3 exploration/watch_landing.py
import math
import time
import gymnasium as gym

# --- Settings ---
CONTINUOUS = False       # False = discrete, True = continuous
EPISODES = 5             # how many landings to watch
STEP_DELAY = 1/60        # seconds between frames
# -----------------

def heuristic(env, s):
    """
    Simple heuristic from the original OpenAI Gym LunarLander demo.
    Works for both continuous and discrete modes.
    """
    # s = [x, y, vx, vy, angle, angularVelocity, leftLegContact, rightLegContact]
    angle_targ = s[0] * 0.5 + s[2] * 1.0          # angle should point towards center
    if angle_targ > 0.4: angle_targ = 0.4         # limit angle
    if angle_targ < -0.4: angle_targ = -0.4
    hover_targ = 0.55 * abs(s[0])                 # target y = 0.55 * |x|
    angle_todo = (angle_targ - s[4]) * 0.5 - (s[5]) * 1.0
    hover_todo = (hover_targ - s[1]) * 0.5 - (s[3]) * 0.5

    if CONTINUOUS:
        a = [0.0, 0.0]
        a[0] = angle_todo * 10
        a[1] = hover_todo * 20
        if s[6] or s[7]:  # legs have contact
            a[1] = -0.5
        a[0] = max(-1, min(1, a[0]))
        a[1] = max(-1, min(1, a[1]))
        return a
    else:
        # discrete: 0 noop, 1 left, 2 main engine, 3 right
        a = 0
        if s[6] or s[7]:  # legs touching ground
            if s[2] > 0.5: a = 1
            elif s[2] < -0.5: a = 3
            return a
        if hover_todo > abs(angle_todo) and hover_todo > 0.05:
            a = 2
        elif angle_todo < -0.05:
            a = 3
        elif angle_todo > +0.05:
            a = 1
        return a

# --- main ---
env = gym.make("LunarLander-v3", render_mode="human", continuous=CONTINUOUS)

for ep in range(1, EPISODES + 1):
    obs, info = env.reset()
    total_reward = 0
    while True:
        act = heuristic(env, obs)
        obs, r, terminated, truncated, info = env.step(act)
        total_reward += r
        if STEP_DELAY:
            time.sleep(STEP_DELAY)
        if terminated or truncated:
            print(f"Episode {ep} done. Return = {total_reward:.1f}")
            break

print("Finished watching.")
time.sleep(1)
env.close()
