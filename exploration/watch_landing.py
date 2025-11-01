#!/usr/bin/env python3
# python3 exploration/watch_landing_verbose.py
import csv
import math
import time
import argparse
from pathlib import Path

import gymnasium as gym

# ---------- Heuristic (unchanged logic) ----------
def heuristic(obs, continuous: bool):
    """
    Simple heuristic from the original OpenAI Gym LunarLander demo.
    Works for both continuous and discrete modes.

    obs = [x, y, vx, vy, angle, angularVelocity, leftLeg, rightLeg]
    """
    x, y, vx, vy, angle, vang, legL, legR = obs
    angle_targ = x * 0.5 + vx * 1.0           # point toward center
    angle_targ = max(-0.4, min(0.4, angle_targ))
    hover_targ = 0.55 * abs(x)                # target y
    angle_todo = (angle_targ - angle) * 0.5 - (vang) * 1.0
    hover_todo = (hover_targ - y) * 0.5 - (vy) * 0.5

    if continuous:
        a0 = max(-1.0, min(1.0, angle_todo * 10))
        a1 = max(-1.0, min(1.0, hover_todo * 20))
        if legL or legR:
            a1 = -0.5
        return [a0, a1]
    else:
        # discrete: 0 noop, 1 left, 2 main, 3 right
        if legL or legR:
            if vx > 0.5:  return 1
            if vx < -0.5: return 3
            return 0
        if hover_todo > abs(angle_todo) and hover_todo > 0.05:
            return 2
        if angle_todo < -0.05:
            return 3
        if angle_todo > +0.05:
            return 1
        return 0

# ---------- Pretty formatting ----------
def deg(rad): return rad * 180.0 / math.pi

def action_str(action, continuous: bool):
    if continuous:
        return f"[steer={action[0]: .3f}, main={action[1]: .3f}]"
    # discrete mapping
    names = {0: "noop", 1: "left", 2: "main", 3: "right"}
    return f"{action} ({names.get(action, '?')})"

def print_header():
    print(
        "step |      x      y |     vx     vy |  angle  ang_v | legs(L,R)|     action    |    r_step   R_cum"
    )
    print("-"*104)

def print_row(step, obs, act, r, R, continuous):
    x, y, vx, vy, ang, vang, legL, legR = obs
    print(
        f"{step:4d} | {x: .3f} {y: .3f} | {vx: .3f} {vy: .3f} |"
        f" {deg(ang): 6.1f} {deg(vang): 6.1f} |   {int(legL)},{int(legR)}    |"
        f" {action_str(act, continuous):>13} | {r: .6f} {R: .1f}"
    )

# ---------- CSV logger (optional) ----------
class CsvLogger:
    def __init__(self, path: Path | None, continuous: bool):
        self.path = path
        self.continuous = continuous
        self.writer = None
        self.fh = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = self.path.open("w", newline="")
            fields = ["episode","step","x","y","vx","vy","angle_rad","ang_vel_rad",
                      "left_leg","right_leg","action"]
            if continuous:
                fields += ["action_steer","action_main"]
            fields += ["reward","return_cum","terminated","truncated"]
            self.writer = csv.DictWriter(self.fh, fieldnames=fields)
            self.writer.writeheader()

    def log(self, ep, step, obs, act, r, R, term, trunc):
        if not self.writer: return
        x, y, vx, vy, ang, vang, legL, legR = obs
        row = dict(episode=ep, step=step, x=x, y=y, vx=vx, vy=vy,
                   angle_rad=ang, ang_vel_rad=vang,
                   left_leg=int(legL), right_leg=int(legR),
                   action=act if not self.continuous else "")
        if self.continuous:
            row["action_steer"] = float(act[0])
            row["action_main"]  = float(act[1])
        row.update(reward=r, return_cum=R, terminated=bool(term), truncated=bool(trunc))
        self.writer.writerow(row)

    def close(self):
        if self.fh:
            self.fh.close()

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="Watch LunarLander with full obs/action readout.")
    parser.add_argument("--continuous", action="store_true", help="Use continuous actions (default: discrete).")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to watch.")
    parser.add_argument("--fps", type=float, default=60.0, help="Render FPS (sleep between steps).")
    parser.add_argument("--log_csv", type=Path, default=None, help="If set, save a CSV log to this path.")
    args = parser.parse_args()

    env = gym.make("LunarLander-v3",
                   render_mode="human",
                   continuous=bool(args.continuous))

    logger = CsvLogger(args.log_csv, args.continuous)
    step_delay = 1.0/args.fps if args.fps > 0 else 0.0

    try:
        for ep in range(1, args.episodes + 1):
            obs, info = env.reset()
            R = 0.0
            step = 0
            print(f"\n=== Episode {ep} ===")
            print_header()
            while True:
                act = heuristic(obs, args.continuous)
                obs, r, terminated, truncated, info = env.step(act)
                step += 1
                R += r

                print_row(step, obs, act, r, R, args.continuous)
                logger.log(ep, step, obs, act, r, R, terminated, truncated)

                if step_delay: time.sleep(step_delay)
                if terminated or truncated:
                    print(f"Episode {ep} done. Return = {R:.1f}, steps = {step}")
                    break
        print("Finished watching.")
        time.sleep(0.5)
    finally:
        logger.close()
        env.close()

if __name__ == "__main__":
    main()
