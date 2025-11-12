# train_agent.py
from stable_baselines3 import PPO
from gymnasium.wrappers import TimeLimit
from trading_env import StockTradingEnv
from prepare_data import get_stock_data

# load data (AAPL default)
data = get_stock_data("AAPL", start="2016-01-01", end="2023-12-31")

# build env and (optionally) cap episode length
env = StockTradingEnv(data)
env = TimeLimit(env, max_episode_steps=500)

# train PPO
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)

# save model
model.save("trading_agent_ppo")
print("💾 Model saved as trading_agent_ppo.zip")
