"""Computes the full Greeks surface (delta, gamma, vega, theta) from the
calibrated SVI implied-vol surface -- Black-Scholes Greeks, fed the SVI
slice's implied vol at each (strike, expiry) point, exactly as specified
(BS Greeks are fine once you already have the IV from the calibrated
surface; that's the whole point of building the surface)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .black_scholes import greeks
from .svi import SVIParams


def compute_greeks_grid(
    spot: float,
    rate: float,
    svi_by_expiry: dict[str, tuple[SVIParams, float]],
    ttm_by_expiry: dict[str, float],
    moneyness_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    if moneyness_grid is None:
        moneyness_grid = np.linspace(0.85, 1.15, 25)

    rows = []
    for expiry, (svi_params, _rmse) in svi_by_expiry.items():
        ttm = ttm_by_expiry[expiry]
        k_grid = np.log(moneyness_grid)
        ivs = svi_params.implied_vol(k_grid, ttm)

        for moneyness, k, iv in zip(moneyness_grid, k_grid, ivs):
            strike = spot * moneyness
            g = greeks(spot, strike, rate, iv, ttm, "call")
            rows.append({
                "expiry": expiry, "ttm": ttm, "moneyness": moneyness, "strike": strike, "implied_vol": iv,
                **g,
            })

    return pd.DataFrame(rows)
