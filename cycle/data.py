"""Price/volume data loader. yfinance is the default free source."""
from __future__ import annotations

import pandas as pd


def load_prices(ticker: str, years: float = 2.0) -> pd.DataFrame:
    import yfinance as yf

    hist = yf.Ticker(ticker).history(period=f"{int(years * 365)}d", interval="1d", auto_adjust=True)
    if hist.empty:
        raise ValueError(f"No price data returned for {ticker!r}")
    df = hist.rename(columns={"Close": "close", "Volume": "volume"})[["close", "volume"]]
    return df.dropna()
