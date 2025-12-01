import gymnasium as gym
import numpy as np
import os
import time

from pynput import keyboard

pressed_keys = set()

def on_press(key):
    # letter keys (a, w, etc.)
    if hasattr(key, "char"):
        pressed_keys.add(key.char)
    else:
        # special keys (arrows)
        pressed_keys.add(key)

def on_release(key):
    if hasattr(key, "char"):
        pressed_keys.discard(key.char)
    else:
        pressed_keys.discard(key)

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()


def get_human_action():
    # gas
    if "w" in pressed_keys or keyboard.Key.up in pressed_keys:
        return 3

    # brake
    if "s" in pressed_keys or keyboard.Key.down in pressed_keys:
        return 4

    # right
    if "d" in pressed_keys or keyboard.Key.right in pressed_keys:
        return 1

    # left
    if "a" in pressed_keys or keyboard.Key.left in pressed_keys:
        return 2

    return 0


def observe_car_racing(episodes=1):
    env = gym.make("CarRacing-v3", render_mode="human", continuous=False)
    obs_buffer = []
    act_buffer = []
    rew_buffer = []
    done_buffer = []
    for episode in range(episodes):
        observation, info = env.reset()
        done = False
        while not done:
            action = get_human_action()
            time.sleep(0.05)  # optional: small delay so it’s not *too* fast
            obs_buffer.append(observation)
            act_buffer.append(action)
            observation, reward, terminated, truncated, info = env.step(action)
            rew_buffer.append(reward)
            done = terminated or truncated
            done_buffer.append(done)
            print(f"Episode: {episode+1}, Action: {action}, Terminated: {terminated}, Truncated: {truncated}, Reward: {reward},")

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    timestamp = int(time.time())
    save_path = os.path.join(data_dir, f"car_human_data_{timestamp}.npz")
    np.savez(save_path,
        obs=np.array(obs_buffer),
        actions=np.array(act_buffer),
        rewards=np.array(rew_buffer),
        dones=np.array(done_buffer))
    print(f"Saved data to: {save_path}")

if __name__ == "__main__":
    observe_car_racing(1)