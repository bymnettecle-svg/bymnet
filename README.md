# bymnet: market-cycle tool

Labels where a ticker sits in its market cycle (Accumulation, Markup, Distribution, Markdown)
and writes a short cited brief. Descriptive only: not a forecast, not investment advice.
Check output against your firm's communications rules before client use.

## How it works
| Layer | File | Notes |
|---|---|---|
| Prices/volume | `cycle/data.py` | yfinance, daily bars |
| Phase label | `cycle/classifier.py` | Deterministic rules. **Shared source of truth: change rules here only, via PR.** |
| Context | `cycle/brief.py` | Tavily search (past month), cited |
| Brief | `cycle/brief.py` | Claude explains the label; it cannot change it |

## Run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your own keys; never commit .env
python cli.py AAPL MSFT --no-brief   # label only
python cli.py AAPL                   # label + Tavily context + Claude brief
pytest
```
Each collaborator uses their own API keys.
