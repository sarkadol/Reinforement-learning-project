import gymnasium as gym
import numpy as np
import os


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
            action = env.action_space.sample()  # Replace with expert policy if available
            obs_buffer.append(observation)
            act_buffer.append(action)
            observation, reward, terminated, truncated, info = env.step(action)
            rew_buffer.append(reward)
            done = terminated or truncated
            done_buffer.append(done)
            print(f"Episode: {episode+1}, Action: {action}, Terminated: {terminated}, Truncated: {truncated}, Reward: {reward},")

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    save_path = os.path.join(data_dir, "car_random_data.npz")
    np.savez(save_path,
        obs=np.array(obs_buffer),
        actions=np.array(act_buffer),
        rewards=np.array(rew_buffer),
        dones=np.array(done_buffer))
    print(f"Saved data to: {save_path}")

if __name__ == "__main__":
    observe_car_racing(1)