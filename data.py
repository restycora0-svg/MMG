from __future__ import annotations
import pandas as pd
import numpy as np

REQUIRED = {"timestamp", "symbol", "price"}

def load_ticks(file_or_path) -> pd.DataFrame:
    df = pd.read_csv(file_or_path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["timestamp", "symbol", "price"])
    df["symbol"] = df["symbol"].astype(str)
    if "last_digit" in df.columns:
        digits = pd.to_numeric(df["last_digit"], errors="coerce")
        valid = digits.between(0, 9) & (digits % 1 == 0)
        df = df.loc[valid].copy()
        df["digit"] = digits.loc[valid].astype(int)
    else:
        # Decimal arithmetic is preferable for production feeds. This conversion
        # is suitable for an initial CSV prototype; verify source rounding rules.
        df["digit"] = (np.rint(df["price"].to_numpy() * 100).astype("int64") % 10)
    return df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

def sample_ticks(n: int = 5000, seed: int = 7) -> pd.DataFrame:
    """Synthetic uniform sample for testing the dashboard, not real market data."""
    rng = np.random.default_rng(seed)
    digits = rng.integers(0, 10, n)
    cents = rng.integers(0, 100, n)
    prices = 1000 + digits / 100 + cents / 10000
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="s", tz="UTC"),
        "symbol": "SAMPLE — NOT LIVE DATA",
        "price": prices,
        "digit": digits
    })
