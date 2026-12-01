import numpy as np
from mmg.analysis import digit_summary, transition_matrix, expected_value, contract_baseline

def test_uniform_summary_counts():
    x = np.tile(np.arange(10), 100)
    s = digit_summary(x)
    assert s["n"] == 1000
    assert np.all(s["counts"] == 100)
    assert s["even_rate"] == 0.5

def test_transition_matrix_shape():
    counts, probs = transition_matrix([1, 2, 1, 2, 1])
    assert counts.shape == (10, 10)
    assert probs[1, 2] == 1.0

def test_differ_baseline():
    assert contract_baseline("Differ a chosen digit") == 0.9

def test_expected_value():
    assert round(expected_value(0.5, 1.98), 4) == -0.01
