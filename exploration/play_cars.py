import gymnasium as gym

env = gym.make("CarRacing-v3", render_mode="human")
obs, info = env.reset()
done = False
while not done:
    # Example: random control (you can modify this to keyboard input)
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
env.close()
