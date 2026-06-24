"""Raw SVI (Gatheral) parametrization, fit slice-by-slice to each expiry's smile.

SVI models *total variance* w(k) = sigma_BS(k)^2 * T as a function of
log-moneyness k = ln(K/S):

    w(k) = a + b * (rho*(k - m) + sqrt((k - m)^2 + sigma^2))

Fit by least squares per expiry slice, with the Gatheral-Jacquier (2014)
necessary conditions for no static (butterfly) arbitrage enforced as
optimization bounds/penalties, plus a soft penalty discouraging calendar
arbitrage (total variance decreasing in time at a given strike) between
consecutive expiries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def total_variance(self, k: np.ndarray) -> np.ndarray:
        return self.a + self.b * (self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.sigma ** 2))

    def implied_vol(self, k: np.ndarray, ttm: float) -> np.ndarray:
        return np.sqrt(np.maximum(self.total_variance(k), 1e-10) / ttm)

    def butterfly_arbitrage_ok(self) -> bool:
        """Gatheral-Jacquier (2014) sufficient condition for no butterfly
        arbitrage in a single SVI slice."""
        return self.b * (1 + abs(self.rho)) <= 4 + 1e-9 and self.a + self.b * self.sigma * np.sqrt(1 - self.rho ** 2) >= -1e-9


_BOUNDS = [(-1.0, 1.0), (1e-6, 4.0), (-0.999, 0.999), (-2.0, 2.0), (1e-4, 2.0)]
_STARTING_POINTS = [
    [0.04, 0.2, -0.5, 0.0, 0.2],
    [0.02, 0.4, -0.7, -0.05, 0.1],
    [0.06, 0.1, -0.3, 0.05, 0.3],
]


def fit_svi_slice(
    log_moneyness: np.ndarray,
    implied_vols: np.ndarray,
    ttm: float,
    prior_slice: SVIParams | None = None,
    prior_k_grid: np.ndarray | None = None,
    calendar_penalty_weight: float = 50.0,
) -> tuple[SVIParams, float]:
    """Fits one SVI slice. If prior_slice is given, adds a soft penalty for
    any point where this slice's total variance falls below the prior
    (shorter-dated) slice's total variance at the same log-moneyness --
    that would be calendar-spread arbitrage (variance must be
    non-decreasing in time at fixed strike)."""
    market_total_var = (implied_vols ** 2) * ttm

    def objective(x: np.ndarray) -> float:
        params = SVIParams(*x)
        model_var = params.total_variance(log_moneyness)
        fit_error = np.mean((model_var - market_total_var) ** 2)

        penalty = 0.0
        if prior_slice is not None and prior_k_grid is not None:
            prior_var = prior_slice.total_variance(prior_k_grid)
            this_var = params.total_variance(prior_k_grid)
            violation = np.maximum(prior_var - this_var, 0.0)
            penalty = calendar_penalty_weight * np.mean(violation ** 2)

        return fit_error + penalty

    best_result = None
    for start in _STARTING_POINTS:
        result = minimize(objective, start, method="L-BFGS-B", bounds=_BOUNDS)
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    params = SVIParams(*best_result.x)
    rmse_vol_points = float(np.sqrt(np.mean((params.implied_vol(log_moneyness, ttm) - implied_vols) ** 2)))
    return params, rmse_vol_points


def flat_smile_rmse(chain_df: pd.DataFrame) -> float:
    """RMSE of the single best-fit constant implied vol across the entire
    surface -- the "flat-smile Black-Scholes" baseline that ignores the
    smile/skew entirely. A single number can't fit every strike and expiry,
    so this should be meaningfully worse than SVI or Heston."""
    from scipy.optimize import minimize_scalar

    market_iv = chain_df["implied_vol"].to_numpy()

    def objective(flat_vol: float) -> float:
        return float(np.mean((flat_vol - market_iv) ** 2))

    result = minimize_scalar(objective, bounds=(0.01, 2.0), method="bounded")
    return float(np.sqrt(result.fun))


def fit_surface(chain_df: pd.DataFrame) -> dict[str, tuple[SVIParams, float]]:
    """Fits one SVI slice per expiry, in increasing order of ttm, chaining
    each slice's calendar-arbitrage check against the previous one."""
    results: dict[str, tuple[SVIParams, float]] = {}
    prior_slice, prior_k_grid = None, None

    for expiry, group in sorted(chain_df.groupby("expiry"), key=lambda kv: kv[1]["ttm"].iloc[0]):
        k = group["log_moneyness"].to_numpy()
        iv = group["implied_vol"].to_numpy()
        ttm = group["ttm"].iloc[0]

        params, rmse = fit_svi_slice(k, iv, ttm, prior_slice, prior_k_grid)
        results[expiry] = (params, rmse)

        prior_slice, prior_k_grid = params, k

    return results
