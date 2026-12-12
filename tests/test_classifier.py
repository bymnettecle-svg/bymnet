import numpy as np
import pandas as pd
import pytest

from cycle.classifier import classify


def make(path_fn, n=400, seed=0, vol_bias=1.0):
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    close = path_fn(x) * (1 + rng.normal(0, 0.004, n))
    chg = np.diff(close, prepend=close[0])
    vol = 1e6 * np.where(chg > 0, vol_bias, 1 / vol_bias) * (1 + rng.normal(0, 0.05, n))
    return pd.DataFrame({"close": close, "volume": vol})


def test_markup():
    df = make(lambda x: 50 * np.exp(0.002 * x), vol_bias=1.2)
    assert classify(df).phase == "Markup"


def test_markdown():
    df = make(lambda x: 150 * np.exp(-0.002 * x), vol_bias=0.8)
    assert classify(df).phase == "Markdown"


def test_too_short_raises():
    with pytest.raises(ValueError):
        classify(make(lambda x: 100 + x, n=100))


def test_deterministic():
    df = make(lambda x: 50 * np.exp(0.002 * x))
    a, b = classify(df), classify(df)
    assert a.phase == b.phase and a.scores == b.scores


def test_accumulation():
    def f(x):
        return np.where(x < 250, 100 * np.exp(-0.0027 * x), 100 * np.exp(-0.0027 * 250) * (1 + 0.0004 * (x - 250)))

    assert classify(make(f, vol_bias=1.1)).phase == "Accumulation"


def test_distribution():
    def f(x):
        return np.where(x < 300, 50 * np.exp(0.003 * np.minimum(x, 300)), 50 * np.exp(0.9) * (1 - 0.0011 * (x - 300)))

    assert classify(make(f, vol_bias=0.85)).phase == "Distribution"
