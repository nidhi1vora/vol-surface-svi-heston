"""Fetches today's real, live SPY option chain across multiple expiries and
strikes, and computes each quote's own implied vol via Black-Scholes
inversion (not just trusting yfinance's pre-computed impliedVolatility
column, though we keep it around for a sanity-check comparison).

Uses out-of-the-money options by convention (puts below spot, calls above)
-- standard for vol-surface construction since OTM quotes are typically
more liquid and avoid early-exercise/dividend complications relevant to
deep ITM American options.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from .black_scholes import implied_vol

RISK_FREE_RATE = 0.045  # reasonable current short-term proxy; see README


def fetch_full_chain(
    ticker: str = "SPY",
    max_expiries: int = 10,
    min_days_to_expiry: int = 5,
    moneyness_range: tuple[float, float] = (0.85, 1.15),
    min_volume: int = 5,
    min_mid_price: float = 0.15,
) -> pd.DataFrame:
    """min_mid_price excludes near-worthless far-OTM/short-dated quotes
    (e.g. a $0.025 put) where implied vol is hypersensitive to tiny price
    differences, bid/ask rounding, and dividend assumptions -- a real
    instability in IV inversion for deep-tail options, not specific to this
    implementation (confirmed by comparing against yfinance's own IV: the
    BS formula reproduces the market mid price exactly either way, but tiny
    price differences map to large IV differences out in the tails)."""
    tk = yf.Ticker(ticker)
    spot = tk.history(period="1d")["Close"].iloc[-1]
    today = datetime.now()

    expiries = [e for e in tk.options if (datetime.strptime(e, "%Y-%m-%d") - today).days >= min_days_to_expiry]
    expiries = expiries[:max_expiries]

    rows = []
    for expiry in expiries:
        ttm = (datetime.strptime(expiry, "%Y-%m-%d") - today).days / 365.0
        chain = tk.option_chain(expiry)

        for option_type, table in [("put", chain.puts), ("call", chain.calls)]:
            otm = table[(table["bid"] > 0) & (table["ask"] > 0) & (table["volume"].fillna(0) >= min_volume)]
            otm = otm[(otm["strike"] / spot >= moneyness_range[0]) & (otm["strike"] / spot <= moneyness_range[1])]

            if option_type == "put":
                otm = otm[otm["strike"] <= spot]
            else:
                otm = otm[otm["strike"] >= spot]

            for _, row in otm.iterrows():
                mid = (row["bid"] + row["ask"]) / 2.0
                if mid < min_mid_price:
                    continue
                try:
                    iv = implied_vol(mid, spot, row["strike"], RISK_FREE_RATE, ttm, option_type)
                except ValueError:
                    continue  # quote violates no-arbitrage bounds (stale/bad data); skip it

                rows.append({
                    "expiry": expiry,
                    "ttm": ttm,
                    "strike": float(row["strike"]),
                    "option_type": option_type,
                    "mid_price": float(mid),
                    "implied_vol": iv,
                    "yfinance_iv": float(row["impliedVolatility"]),
                    "log_moneyness": float(np.log(row["strike"] / spot)),
                    "spot": float(spot),
                })

    return pd.DataFrame(rows)
