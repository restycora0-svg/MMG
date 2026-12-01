from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chisquare, norm


def digit_summary(digits) -> dict:
    x = np.asarray(digits, dtype=int)
    x = x[(x >= 0) & (x <= 9)]
    n = int(x.size)
    counts = np.bincount(x, minlength=10)
    freq = counts / n if n else np.zeros(10)
    chi2, p = chisquare(counts, f_exp=np.full(10, n / 10)) if n else (None, None)
    even = int(np.sum(x % 2 == 0))
    return {
        "n": n, "counts": counts.tolist(), "frequencies": freq.tolist(),
        "even": even, "odd": n-even, "even_rate": even/n if n else None,
        "chi2": float(chi2) if chi2 is not None else None,
        "chi2_p": float(p) if p is not None else None,
        "parity_p": float(binomtest(even, n, 0.5).pvalue) if n else None,
    }


def transition_matrix(digits):
    x = np.asarray(digits, dtype=int)
    counts = np.zeros((10, 10), dtype=int)
    if x.size > 1:
        np.add.at(counts, (x[:-1], x[1:]), 1)
    totals = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, totals, out=np.zeros((10, 10), float), where=totals != 0)
    return counts, probs


def lag_correlations(digits, max_lag=20):
    x = np.asarray(digits, dtype=float)
    rows = []
    for lag in range(1, max_lag+1):
        if x.size <= lag or np.std(x[:-lag]) == 0 or np.std(x[lag:]) == 0:
            corr = np.nan
        else:
            corr = float(np.corrcoef(x[:-lag], x[lag:])[0, 1])
        rows.append({"lag": lag, "correlation": corr})
    return pd.DataFrame(rows)


def expected_value(hit_rate: float, gross_return: float) -> float:
    """Net expected profit per unit stake; gross_return includes returned stake."""
    if not 0 <= hit_rate <= 1 or gross_return <= 0:
        raise ValueError("Invalid hit rate or gross return.")
    return hit_rate * (gross_return - 1) - (1 - hit_rate)


def walk_forward_parity(digits, train_size: int, test_size: int, gross_return=1.98):
    """Expanding chronological evaluation; no future observations enter training."""
    x = np.asarray(digits, dtype=int)
    if train_size < 1 or test_size < 1:
        raise ValueError("Window sizes must be positive.")
    rows, cursor = [], train_size
    while cursor < len(x):
        train, test = x[:cursor], x[cursor:cursor+test_size]
        even_rate = float(np.mean(train % 2 == 0))
        predict_even = even_rate >= 0.5
        wins = int(np.sum((test % 2 == 0) == predict_even))
        n = len(test)
        rate = wins/n
        rows.append({
            "train_end_index": cursor,
            "predicted_side": "Even" if predict_even else "Odd",
            "training_even_rate": even_rate, "test_n": n, "wins": wins,
            "hit_rate": rate,
            "net_per_unit_staked": expected_value(rate, gross_return),
        })
        cursor += test_size
    return pd.DataFrame(rows)


def contract_baseline(contract: str) -> float:
    values = {
        "Even/Odd": .5, "Match a chosen digit": .1, "Differ a chosen digit": .9,
        "Over 1": .8, "Under 8": .8, "Over 2": .7, "Under 7": .7,
    }
    if contract not in values:
        raise ValueError(f"Unknown contract: {contract}")
    return values[contract]


def wilson_interval(successes: int, trials: int, confidence=.95):
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Require trials > 0 and 0 <= successes <= trials.")
    z = float(norm.ppf(.5 + confidence/2))
    p = successes/trials
    den = 1 + z*z/trials
    centre = (p + z*z/(2*trials))/den
    margin = z*np.sqrt(p*(1-p)/trials + z*z/(4*trials*trials))/den
    return max(0., centre-margin), min(1., centre+margin)
