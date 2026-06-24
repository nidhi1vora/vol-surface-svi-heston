"""Black-Scholes pricing, brentq implied-vol inversion, and analytic Greeks."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1_d2(spot: float, strike: float, rate: float, vol: float, ttm: float) -> tuple[float, float]:
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol ** 2) * ttm) / (vol * np.sqrt(ttm))
    d2 = d1 - vol * np.sqrt(ttm)
    return d1, d2


def bs_price(spot: float, strike: float, rate: float, vol: float, ttm: float, option_type: str = "call") -> float:
    if ttm <= 0 or vol <= 0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)

    d1, d2 = _d1_d2(spot, strike, rate, vol, ttm)
    if option_type == "call":
        return spot * norm.cdf(d1) - strike * np.exp(-rate * ttm) * norm.cdf(d2)
    return strike * np.exp(-rate * ttm) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    rate: float,
    ttm: float,
    option_type: str = "call",
    vol_bounds: tuple[float, float] = (1e-4, 5.0),
) -> float:
    intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
    if market_price < intrinsic - 1e-8:
        raise ValueError(f"Market price {market_price} below intrinsic {intrinsic} -- arbitrage violation")

    def objective(vol: float) -> float:
        return bs_price(spot, strike, rate, vol, ttm, option_type) - market_price

    lo, hi = vol_bounds
    if objective(lo) * objective(hi) > 0:
        raise ValueError(f"No implied vol in [{lo}, {hi}] brackets price {market_price}")

    return brentq(objective, lo, hi, xtol=1e-8)


def greeks(spot: float, strike: float, rate: float, vol: float, ttm: float, option_type: str = "call") -> dict[str, float]:
    """Theta is per calendar day. Vega is per 1 vol point (0.01)."""
    if ttm <= 0 or vol <= 0:
        return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

    d1, d2 = _d1_d2(spot, strike, rate, vol, ttm)
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (spot * vol * np.sqrt(ttm))
    vega = spot * pdf_d1 * np.sqrt(ttm) / 100.0

    if option_type == "call":
        delta = norm.cdf(d1)
        theta_annual = -spot * pdf_d1 * vol / (2 * np.sqrt(ttm)) - rate * strike * np.exp(-rate * ttm) * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        theta_annual = -spot * pdf_d1 * vol / (2 * np.sqrt(ttm)) + rate * strike * np.exp(-rate * ttm) * norm.cdf(-d2)

    return {"delta": float(delta), "gamma": float(gamma), "vega": float(vega), "theta": float(theta_annual / 365.0)}
