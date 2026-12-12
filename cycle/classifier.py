"""Deterministic market-cycle phase classifier (Wyckoff-style).

Same prices in -> same label out. No LLM is involved here on purpose:
both collaborators get identical labels for identical data.

Phases: Accumulation, Markup, Distribution, Markdown (or Unclear).
Each phase is a checklist of transparent rules; the phase with the highest
share of passed checks wins. If the best share is below MIN_SCORE, or the top
two phases tie, the result is "Unclear".

This describes where price/volume sit relative to trend. It is NOT a forecast
and NOT investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_SCORE = 0.6
MIN_BARS = 252  # need ~1 year of daily bars for the 52-week and 200-day measures


@dataclass
class PhaseResult:
    phase: str
    score: float
    scores: dict[str, float]
    checks: dict[str, dict[str, bool]]
    metrics: dict[str, float]
    notes: list[str] = field(default_factory=list)


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """df needs columns: close, volume (daily bars, oldest first)."""
    if len(df) < MIN_BARS:
        raise ValueError(f"Need at least {MIN_BARS} daily bars, got {len(df)}")
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    last = close.iloc[-1]

    hi252 = close.iloc[-252:].max()
    lo252 = close.iloc[-252:].min()
    rng = hi252 - lo252

    chg = close.diff()
    window = 50
    up_vol = vol.iloc[-window:][chg.iloc[-window:] > 0].sum()
    down_vol = vol.iloc[-window:][chg.iloc[-window:] < 0].sum()

    return {
        "close": float(last),
        "sma50": float(sma50.iloc[-1]),
        "sma200": float(sma200.iloc[-1]),
        "pct_vs_sma200": float(last / sma200.iloc[-1] - 1),
        "sma200_slope_20d": float(sma200.iloc[-1] / sma200.iloc[-21] - 1),
        "sma50_slope_20d": float(sma50.iloc[-1] / sma50.iloc[-21] - 1),
        "drawdown_from_52w_high": float(last / hi252 - 1),
        "range_position_52w": float((last - lo252) / rng) if rng > 0 else 0.5,
        "up_down_volume_ratio_50d": float(up_vol / down_vol) if down_vol > 0 else float("inf"),
    }


def _checks(m: dict[str, float]) -> dict[str, dict[str, bool]]:
    return {
        "Accumulation": {
            "price at/below 200-day average (within +5%)": m["pct_vs_sma200"] < 0.05,
            "200-day slope flat (-1% to +1.5% over 20d)": -0.01 <= m["sma200_slope_20d"] <= 0.015,
            "lower half of 52-week range": m["range_position_52w"] < 0.5,
            "stabilizing: close >= 98% of 50-day average": m["close"] >= 0.98 * m["sma50"],
            "deep drawdown (>= 15% off 52w high)": m["drawdown_from_52w_high"] <= -0.15,
            "buyers active: up/down volume >= 1.0": m["up_down_volume_ratio_50d"] >= 1.0,
        },
        "Markup": {
            "price above 200-day average": m["pct_vs_sma200"] > 0,
            "50-day above 200-day average": m["sma50"] > m["sma200"],
            "200-day rising (> +1% over 20d)": m["sma200_slope_20d"] > 0.01,
            "price at/above 50-day average": m["close"] >= m["sma50"],
            "within 10% of 52w high": m["drawdown_from_52w_high"] >= -0.10,
            "buyers active: up/down volume >= 1.0": m["up_down_volume_ratio_50d"] >= 1.0,
        },
        "Distribution": {
            "price near/above 200-day (>= -5%)": m["pct_vs_sma200"] >= -0.05,
            "upper part of 52-week range (> 60%)": m["range_position_52w"] > 0.6,
            "200-day trend flattening (< +1% over 20d)": m["sma200_slope_20d"] < 0.01,
            "momentum fading: price < 50-day or 50-day falling": (
                m["close"] < m["sma50"] or m["sma50_slope_20d"] <= 0
            ),
            "pullback of 5-20% from 52w high": -0.20 <= m["drawdown_from_52w_high"] <= -0.05,
            "sellers active: up/down volume < 1.0": m["up_down_volume_ratio_50d"] < 1.0,
        },
        "Markdown": {
            "price below 200-day average": m["pct_vs_sma200"] < 0,
            "50-day below 200-day average": m["sma50"] < m["sma200"],
            "200-day falling (< -1% over 20d)": m["sma200_slope_20d"] < -0.01,
            "price at/below 50-day average": m["close"] <= m["sma50"],
            "deep drawdown (>= 20% off 52w high)": m["drawdown_from_52w_high"] <= -0.20,
            "sellers active: up/down volume < 1.0": m["up_down_volume_ratio_50d"] < 1.0,
        },
    }


def classify(df: pd.DataFrame) -> PhaseResult:
    m = compute_metrics(df)
    checks = _checks(m)
    scores = {p: sum(c.values()) / len(c) for p, c in checks.items()}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, best_s), (_, second_s) = ranked[0], ranked[1]

    notes = []
    if best_s < MIN_SCORE:
        phase = "Unclear"
        notes.append(f"Best match scored {best_s:.0%}, below the {MIN_SCORE:.0%} threshold.")
    elif np.isclose(best_s, second_s):
        phase = "Unclear"
        notes.append(f"{ranked[0][0]} and {ranked[1][0]} tied at {best_s:.0%}: likely a transition.")
    else:
        phase = best
        if best_s - second_s < 0.17:
            notes.append(f"Close call vs {ranked[1][0]} ({second_s:.0%}): possible transition.")
    return PhaseResult(phase, best_s, scores, checks, m, notes)
