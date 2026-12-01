from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import chisquare, binomtest

def digit_summary(digits):
    x = np.asarray(digits, dtype=int)
    x = x[(x >= 0) & (x <= 9)]
    n = len(x)
    counts = np.bincount(x, minlength=10)
    expected = np.full(10, n / 10) if n else np.zeros(10)
    chi = chisquare(counts, expected) if n else None
    even = int(np.sum(x % 2 == 0))
    odd = n - even
    parity = binomtest(even, n, 0.5) if n else None
    return {
        "n": n, "counts": counts, "frequencies": counts / n if n else np.zeros(10),
        "chi2": float(chi.statistic) if chi else None,
        "chi2_p": float(chi.pvalue) if chi else None,
        "even": even, "odd": odd,
        "even_rate": even / n if n else None,
        "parity_p": float(parity.pvalue) if parity else None,
    }

def transition_matrix(digits):
    x = np.asarray(digits, dtype=int)
    mat = np.zeros((10, 10), dtype=int)
    if len(x) > 1:
        np.add.at(mat, (x[:-1], x[1:]), 1)
    row_sums = mat.sum(axis=1, keepdims=True)
    probs = np.divide(mat, row_sums, out=np.zeros_like(mat, dtype=float), where=row_sums != 0)
    return mat, probs

def lag_correlations(digits, max_lag=10):
    x = np.asarray(digits, dtype=float)
    out = []
    for lag in range(1, max_lag + 1):
        if len(x) <= lag + 2:
            value = np.nan
        else:
            a, b = x[:-lag], x[lag:]
            value = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else 0.0
        out.append({"lag": lag, "correlation": value})
    return pd.DataFrame(out)

def walk_forward_parity(digits, train_size=1000, test_size=500, payout_multiplier=1.98):
    """
    Baseline walk-forward parity strategy: predict the majority parity in the
    preceding training window. Payout multiplier is gross return including stake.
    This intentionally simple benchmark is not an optimized trading strategy.
    """
    x = np.asarray(digits, dtype=int)
    rows = []
    start = train_size
    while start < len(x):
        end = min(start + test_size, len(x))
        train = x[start-train_size:start]
        test = x[start:end]
        even_rate = np.mean(train % 2 == 0)
        prediction = 0 if even_rate >= 0.5 else 1  # 0 even, 1 odd
        wins = (test % 2 == prediction)
        p = float(np.mean(wins)) if len(wins) else np.nan
        rows.append({
            "test_start_index": start, "test_n": len(test),
            "predicted": "Even" if prediction == 0 else "Odd",
            "hit_rate": p, "net_return_per_unit": p * payout_multiplier - 1,
            "wins": int(wins.sum()), "losses": int(len(wins) - wins.sum())
        })
        start = end
    return pd.DataFrame(rows)

def contract_baseline(contract: str):
    """Uniform-digit hit-rate baseline for common one-tick digit contracts."""
    mapping = {
        "Even/Odd": 0.5,
        "Match a chosen digit": 0.1,
        "Differ a chosen digit": 0.9,
        "Over 1": 0.8,
        "Under 8": 0.8,
        "Over 2": 0.7,
        "Under 7": 0.7,
    }
    return mapping[contract]

def expected_value(hit_rate: float, gross_multiplier: float) -> float:
    """Net expected profit per 1 unit staked, assuming full stake lost on failure."""
    return hit_rate * gross_multiplier - 1.0
