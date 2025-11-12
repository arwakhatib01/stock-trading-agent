# app.py
import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
from stable_baselines3 import PPO
from trading_env import StockTradingEnv

st.set_page_config(page_title="📈 RL Stock Trading Agent", layout="centered")
os.makedirs("data", exist_ok=True)

st.title("💹 Reinforcement Learning Stock Trading Agent")
st.write("Train or evaluate a PPO agent that learns **Buy/Sell/Hold** on stock data.")

# ---------- inputs ----------
symbol = st.text_input("Stock Symbol (e.g. AAPL, TSLA, MSFT):", "AAPL")
start_date = st.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2023-12-31"))

@st.cache_data
def fetch(symbol, start, end):
    df = yf.download(symbol, start=start, end=end)
    df["MA7"] = df["Close"].rolling(7).mean()
    df["MA21"] = df["Close"].rolling(21).mean()
    df = df.dropna()
    return df

if st.button("📥 Fetch Data"):
    df = fetch(symbol, start_date, end_date)
    st.write(df.tail())
    st.line_chart(df["Close"])
    df.to_csv(f"data/{symbol}.csv")
    st.success(f"Saved to data/{symbol}.csv")

model_path = "trading_agent_ppo.zip"

col1, col2 = st.columns(2)

with col1:
    if st.button("🧪 Run Evaluation"):
        if not os.path.exists(f"data/{symbol}.csv"):
            st.error("Please fetch data first.")
        elif not os.path.exists(model_path):
            st.error("Model not found. Train it first with train_agent.py.")
        else:
            model = PPO.load(model_path)
            df = pd.read_csv(f"data/{symbol}.csv")
            env = StockTradingEnv(df)
            obs, _ = env.reset()
            done = False
            portfolio_values = []

            while not done:
                action, _ = model.predict(obs)
                obs, reward, done, _, _ = env.step(action)
                price = float(env.df.iloc[env.current_step]["Close"])
                portfolio_values.append(env.balance + env.shares_held * price)

            st.subheader("📈 Portfolio Value Over Time")
            fig, ax = plt.subplots()
            ax.plot(portfolio_values)
            ax.set_xlabel("Steps")
            ax.set_ylabel("Portfolio Value ($)")
            st.pyplot(fig)

with col2:
    st.info("Train the model from terminal:\n\n`python3 train_agent.py`\n\n(You can add an in-app train button later.)")
