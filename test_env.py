import gymnasium as gym
env = gym.make("CartPole-v1")
print(env.reset()[0])