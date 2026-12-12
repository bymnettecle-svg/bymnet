"""Context from Tavily + a plain-English brief from Claude.

The phase label comes from classifier.py. Claude only explains it, using the
metrics and the cited sources. It must not change the label or give advice.
"""
from __future__ import annotations

import json
import os

from .classifier import PhaseResult

SYSTEM = (
    "You write a short market-cycle brief for a financial professional. "
    "The cycle phase and metrics are computed by code and are final: never "
    "change or second-guess the phase. Use ONLY the supplied metrics and web "
    "sources; cite sources as [n]. State what the evidence shows and what "
    "would change the picture. Do NOT recommend buying, selling or holding, "
    "do not give price targets, and do not call the phase a forecast. "
    "If sources conflict or are thin, say so."
)


def fetch_context(ticker: str, max_results: int = 5) -> list[dict]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    resp = client.search(
        query=f"{ticker} stock latest earnings news analyst outlook",
        search_depth="advanced",
        time_range="month",
        max_results=max_results,
    )
    return [
        {"n": i + 1, "title": r.get("title"), "url": r.get("url"), "snippet": (r.get("content") or "")[:600]}
        for i, r in enumerate(resp.get("results", []))
    ]


def write_brief(ticker: str, result: PhaseResult, sources: list[dict]) -> str:
    import anthropic

    client = anthropic.Anthropic()
    payload = {
        "ticker": ticker,
        "phase": result.phase,
        "phase_scores": {k: round(v, 2) for k, v in result.scores.items()},
        "metrics": {k: round(v, 4) for k, v in result.metrics.items()},
        "classifier_notes": result.notes,
        "sources": sources,
    }
    msg = client.messages.create(
        model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
        max_tokens=700,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps(payload)}],
    )
    return msg.content[0].text
