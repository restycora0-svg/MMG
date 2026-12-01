from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import IO

import numpy as np
import pandas as pd

REQUIRED = {"timestamp", "symbol", "price"}


def price_to_digit(value: object) -> int:
    """Last digit after explicit two-decimal ROUND_HALF_UP rounding."""
    try:
        price = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid price: {value!r}") from exc
    return int(abs(price) * 100) % 10


def load_ticks(source: IO | str) -> pd.DataFrame:
    data = pd.read_csv(source)
    missing = REQUIRED.difference(data.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    data = data.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("Invalid timestamps; use ISO-8601.")
    data["symbol"] = data["symbol"].astype(str).str.strip()
    if (data["symbol"] == "").any():
        raise ValueError("Symbol cannot be empty.")
    if "last_digit" in data.columns:
        d = pd.to_numeric(data["last_digit"], errors="coerce")
        if d.isna().any() or not d.between(0, 9).all() or not np.equal(d, np.floor(d)).all():
            raise ValueError("last_digit must be whole numbers from 0 to 9.")
        data["digit"] = d.astype(int)
    else:
        if pd.to_numeric(data["price"], errors="coerce").isna().any():
            raise ValueError("Price contains non-numeric values.")
        data["digit"] = data["price"].map(price_to_digit)
    data = data.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
    if data.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate timestamps for a symbol detected.")
    return data


def sample_ticks(n: int = 5000, seed: int = 17) -> pd.DataFrame:
    """Synthetic demonstration data only; not a feed from MMG."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    frames = []
    for symbol in ("Volatility 10", "Volatility 25", "Volatility 50"):
        digits = rng.integers(0, 10, n)
        whole = rng.integers(1000, 1100, n)
        tens = rng.integers(0, 10, n)
        prices = [f"{w}.{t}{d}" for w, t, d in zip(whole, tens, digits)]
        frames.append(pd.DataFrame({
            "timestamp": start + pd.to_timedelta(np.arange(n), unit="s"),
            "symbol": symbol, "price": prices, "digit": digits
        }))
    return pd.concat(frames, ignore_index=True)
