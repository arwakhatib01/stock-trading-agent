# prepare_data.py
import os
import pandas as pd
import yfinance as yf

os.makedirs("data", exist_ok=True)

def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    # If MultiIndex columns (e.g., ('Close','AAPL')), flatten to first level
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def get_stock_data(symbol="AAPL", start="2015-01-01", end="2023-12-31"):
    df = yf.download(symbol, start=start, end=end)  # auto_adjust default may be True; it's fine
    df = _flatten_columns(df)

    # Keep the core OHLCV if present
    keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep].copy()

    # Ensure Close exists (fallback to Adj Close)
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    # Compute moving averages
    df["MA7"] = df["Close"].rolling(window=7, min_periods=7).mean()
    df["MA21"] = df["Close"].rolling(window=21, min_periods=21).mean()

    # Numeric dtypes
    for c in ["Open", "High", "Low", "Close", "MA7", "MA21"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop rows with NaNs in required features
    df = df.dropna(subset=[c for c in ["Open","High","Low","Close","MA7","MA21"] if c in df.columns]).copy()
    return df

if __name__ == "__main__":
    data = get_stock_data()
    data.to_csv("data/AAPL.csv")
    print("✅ Data saved at data/AAPL.csv")
