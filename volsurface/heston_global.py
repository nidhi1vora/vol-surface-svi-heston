"""Calibrates a single set of Heston parameters globally across the entire
option chain (all strikes and expiries at once), rather than one expiry at
a time -- this is what makes it meaningfully different from (and harder
than) the single-option Heston fit in the companion options-pricing-heston
project.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize

from .black_scholes import implied_vol


@dataclass
class HestonParams:
    kappa: float
    theta: float
    sigma: float
    rho: float
    v0: float


def _char_func(u: complex, spot: float, rate: float, ttm: float, p: HestonParams) -> complex:
    x0 = np.log(spot)
    a = p.kappa * p.theta
    b = p.kappa

    d = np.sqrt((p.rho * p.sigma * 1j * u - b) ** 2 + p.sigma ** 2 * (1j * u + u ** 2))
    g = (b - p.rho * p.sigma * 1j * u - d) / (b - p.rho * p.sigma * 1j * u + d)

    C = rate * 1j * u * ttm + (a / p.sigma ** 2) * (
        (b - p.rho * p.sigma * 1j * u - d) * ttm - 2 * np.log((1 - g * np.exp(-d * ttm)) / (1 - g))
    )
    D = (b - p.rho * p.sigma * 1j * u - d) / p.sigma ** 2 * (1 - np.exp(-d * ttm)) / (1 - g * np.exp(-d * ttm))

    return np.exp(C + D * p.v0 + 1j * u * x0)


def heston_call_price(spot: float, strike: float, rate: float, ttm: float, p: HestonParams) -> float:
    log_k = np.log(strike)

    def integrand_p1(u: float) -> float:
        cf_num = _char_func(u - 1j, spot, rate, ttm, p)
        cf_den = _char_func(-1j, spot, rate, ttm, p)
        return float(np.real(np.exp(-1j * u * log_k) * cf_num / cf_den / (1j * u)))

    def integrand_p2(u: float) -> float:
        cf = _char_func(u, spot, rate, ttm, p)
        return float(np.real(np.exp(-1j * u * log_k) * cf / (1j * u)))

    p1 = 0.5 + (1 / np.pi) * quad(integrand_p1, 1e-8, 200, limit=200)[0]
    p2 = 0.5 + (1 / np.pi) * quad(integrand_p2, 1e-8, 200, limit=200)[0]
    return spot * p1 - strike * np.exp(-rate * ttm) * p2


def heston_price(spot: float, strike: float, rate: float, ttm: float, p: HestonParams, option_type: str = "call") -> float:
    call = heston_call_price(spot, strike, rate, ttm, p)
    if option_type == "call":
        return call
    return call - spot + strike * np.exp(-rate * ttm)  # put-call parity


_BOUNDS = [(0.01, 15.0), (0.001, 1.5), (0.01, 5.0), (-0.999, 0.999), (0.001, 1.5)]
_STARTING_POINTS = [
    [2.0, 0.04, 0.4, -0.5, 0.04],
    [0.5, 0.04, 1.0, -0.7, 0.04],
]


def calibrate_global(
    chain_df: pd.DataFrame,
    rate: float,
    max_expiries: int = 5,
    max_quotes_per_expiry: int = 6,
    max_iterations: int = 40,
) -> tuple[HestonParams, float]:
    """Subsamples both the number of expiries and the quotes within each
    expiry (evenly spaced across available strikes) so a single global fit
    across many slices stays computationally tractable -- each price
    evaluation requires two numerical integrals (scipy.integrate.quad),
    which is the actual bottleneck, not the optimizer itself. Still a
    genuine joint, multi-slice calibration, just on a representative subset
    rather than every quote.

    Returns (calibrated_params, price_rmse_in_dollars).
    """
    expiries_to_use = sorted(chain_df["expiry"].unique(), key=lambda e: chain_df[chain_df["expiry"] == e]["ttm"].iloc[0])[:max_expiries]
    subset = chain_df[chain_df["expiry"].isin(expiries_to_use)]

    sampled = (
        subset.groupby("expiry", group_keys=False)
        .apply(lambda g: g.iloc[np.linspace(0, len(g) - 1, min(len(g), max_quotes_per_expiry), dtype=int)], include_groups=False)
    )

    spot = subset["spot"].iloc[0]
    quotes = list(zip(sampled["strike"], sampled["ttm"], sampled["mid_price"], sampled["option_type"]))

    def objective(x: np.ndarray) -> float:
        params = HestonParams(*x)
        errors = []
        for strike, ttm, market_price, option_type in quotes:
            try:
                model_price = heston_price(spot, strike, rate, ttm, params, option_type)
            except Exception:
                return 1e6
            if not np.isfinite(model_price):
                return 1e6
            errors.append((model_price - market_price) ** 2)
        return float(np.mean(errors))

    best_result = None
    for start in _STARTING_POINTS:
        result = minimize(objective, start, method="L-BFGS-B", bounds=_BOUNDS, options={"maxiter": max_iterations})
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    params = HestonParams(*best_result.x)
    rmse = float(np.sqrt(best_result.fun))
    return params, rmse


def heston_implied_vol_rmse(chain_df: pd.DataFrame, params: HestonParams, rate: float) -> float:
    """Converts the calibrated Heston model's prices back into implied vols
    (via the same Black-Scholes inversion used on the market quotes) so its
    fit quality can be compared apples-to-apples against the SVI fit, which
    is fit directly in vol space."""
    errors = []
    for _, row in chain_df.iterrows():
        model_price = heston_price(row["spot"], row["strike"], rate, row["ttm"], params, row["option_type"])
        try:
            model_iv = implied_vol(model_price, row["spot"], row["strike"], rate, row["ttm"], row["option_type"])
        except ValueError:
            continue
        errors.append((model_iv - row["implied_vol"]) ** 2)
    return float(np.sqrt(np.mean(errors))) if errors else float("nan")
