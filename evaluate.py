# evaluate.py
from stable_baselines3 import PPO
from trading_env import StockTradingEnv
from prepare_data import get_stock_data
import matplotlib.pyplot as plt

# load data & env
data = get_stock_data("AAPL", start="2019-01-01", end="2023-12-31")
env = StockTradingEnv(data)

# load model
model = PPO.load("trading_agent_ppo")

# run one evaluation episode
obs, _ = env.reset()
done = False
portfolio_values = []

while not done:
    action, _ = model.predict(obs)
    obs, reward, done, _, _ = env.step(action)
    price = float(env.df.iloc[env.current_step]["Close"])
    portfolio_values.append(env.balance + env.shares_held * price)

plt.plot(portfolio_values)
plt.title("Portfolio Value Over Time")
plt.xlabel("Steps")
plt.ylabel("Portfolio Value ($)")
plt.show()
