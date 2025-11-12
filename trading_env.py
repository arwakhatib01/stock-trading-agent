# trading_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, Dict

class StockTradingEnv(gym.Env):
    """
    Observation (8 dims):
      [Close, Open, High, Low, MA7, MA21, Balance, SharesHeld]
    Actions: 0=Hold, 1=Buy 1 share, 2=Sell 1 share
    Reward: portfolio_value/initial_balance each step (+ small sell bonus)
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10_000.0,
        max_steps: Optional[int] = None,
    ):
        super().__init__()

        # 1) Copy/assign dataframe FIRST
        self.df = df.copy().reset_index(drop=True)

        # 1a) Flatten columns defensively
        if isinstance(self.df.columns, pd.MultiIndex):
            self.df.columns = self.df.columns.get_level_values(0)

        # 2) Ensure required columns exist
        required = ["Open", "High", "Low", "Close"]
        for col in required:
            if col not in self.df.columns:
                raise ValueError(f"Missing expected column: {col}")

        # 3) Compute moving averages if missing
        if "MA7" not in self.df.columns:
            self.df["MA7"] = self.df["Close"].rolling(7, min_periods=7).mean()
        if "MA21" not in self.df.columns:
            self.df["MA21"] = self.df["Close"].rolling(21, min_periods=21).mean()

        # 4) Coerce to numeric and drop NaNs (handle only Series)
        for c in ["Open", "High", "Low", "Close", "MA7", "MA21"]:
            if c in self.df.columns:
                ser = self.df[c]
                if isinstance(ser, pd.Series):
                    self.df[c] = pd.to_numeric(ser, errors="coerce")
                else:
                    # If it somehow isn't a Series, force it to one
                    self.df[c] = pd.to_numeric(pd.Series(ser.values), errors="coerce")
        self.df = self.df.dropna(subset=["Open","High","Low","Close","MA7","MA21"]).reset_index(drop=True)

        # 5) Episode length & money
        self.initial_balance = float(initial_balance)
        self.max_steps = (len(self.df) - 1) if max_steps is None else max_steps

        # 6) Spaces
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.finfo(np.float32).max,
            high=np.finfo(np.float32).max,
            shape=(8,),
            dtype=np.float32,
        )

        # 7) Internal state
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_shares_sold = 0
        self.total_sales_value = 0.0

    # ---------- helpers ----------
    def _portfolio_value(self, price: float) -> float:
        return float(self.balance + self.shares_held * price)

    def _next_observation(self) -> np.ndarray:
        row = self.df.iloc[self.current_step]
        cols = ["Close", "Open", "High", "Low", "MA7", "MA21"]
        feats = [float(row[c]) for c in cols]
        obs = np.array(
            feats + [float(self.balance), float(self.shares_held)],
            dtype=np.float32,
        )
        return obs

    # ---------- gym api ----------
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_shares_sold = 0
        self.total_sales_value = 0.0
        return self._next_observation(), {}

    def step(self, action: int):
        price = float(self.df.iloc[self.current_step]["Close"])
        reward = 0.0

        # buy 1
        if action == 1 and self.balance >= price:
            self.balance -= price
            self.shares_held += 1

        # sell 1
        elif action == 2 and self.shares_held > 0:
            self.balance += price
            self.shares_held -= 1
            self.total_shares_sold += 1
            self.total_sales_value += price
            reward += price  # small incentive on sells

        # advance time
        self.current_step += 1
        done = self.current_step >= self.max_steps

        # portfolio-based reward
        pv = self._portfolio_value(price)
        reward += pv / self.initial_balance
        if done:
            reward += (pv - self.initial_balance) / self.initial_balance

        obs = self._next_observation() if not done else np.zeros(self.observation_space.shape, dtype=np.float32)
        info = {}
        return obs, float(reward), done, False, info
