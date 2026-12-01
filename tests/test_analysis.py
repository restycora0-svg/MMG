import numpy as np

from mmg.analysis import contract_baseline, digit_summary, expected_value, transition_matrix, wilson_interval
from mmg.data import price_to_digit, sample_ticks


def test_price_digit():
    assert price_to_digit("123.47") == 7
    assert price_to_digit("123.40") == 0


def test_digit_summary():
    result = digit_summary(np.arange(10))
    assert result["n"] == 10
    assert result["counts"] == [1] * 10
    assert result["even"] == 5


def test_transitions():
    counts, probs = transition_matrix([1, 2, 1, 2, 1])
    assert counts[1, 2] == 2
    assert np.isclose(probs[1].sum(), 1)


def test_baselines_and_ev():
    assert contract_baseline("Differ a chosen digit") == .9
    assert contract_baseline("Even/Odd") == .5
    assert np.isclose(expected_value(.5, 1.98), -.01)


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert low < .5 < high


def test_sample_data_digit_consistency():
    sample = sample_ticks(50)
    assert sample["digit"].between(0, 9).all()
    assert all(price_to_digit(p) == d for p, d in zip(sample["price"], sample["digit"]))
