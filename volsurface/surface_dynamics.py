"""Daily snapshot collection: summarizes today's calibrated surface (ATM vol
and skew per expiry) and appends one row per expiry to a local CSV history.

Run this script once per trading day to build up a real historical record
of how the surface actually moved -- a true "30 consecutive trading days"
study (e.g. around an FOMC date) requires running it for 30 real days; see
README for why this can't be backfilled with free data.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .svi import SVIParams

HISTORY_PATH = "history/surface_snapshots.csv"


def summarize_slice(expiry: str, ttm: float, params: SVIParams, rmse: float) -> dict:
    atm_vol = float(params.implied_vol(np.array([0.0]), ttm)[0])

    eps = 0.01
    iv_up = params.implied_vol(np.array([eps]), ttm)[0]
    iv_down = params.implied_vol(np.array([-eps]), ttm)[0]
    atm_skew = float((iv_up - iv_down) / (2 * eps))  # d(IV)/d(log-moneyness) near k=0

    return {
        "snapshot_date": date.today().isoformat(),
        "expiry": expiry,
        "ttm": ttm,
        "atm_vol": atm_vol,
        "atm_skew": atm_skew,
        "svi_rmse": rmse,
        "a": params.a, "b": params.b, "rho": params.rho, "m": params.m, "sigma": params.sigma,
    }


def append_snapshot(svi_by_expiry: dict[str, tuple[SVIParams, float]], ttm_by_expiry: dict[str, float], path: str = HISTORY_PATH) -> pd.DataFrame:
    rows = [
        summarize_slice(expiry, ttm_by_expiry[expiry], params, rmse)
        for expiry, (params, rmse) in svi_by_expiry.items()
    ]
    new_rows = pd.DataFrame(rows)

    try:
        existing = pd.read_csv(path)
        combined = pd.concat([existing, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(subset=["snapshot_date", "expiry"], keep="last")
    except FileNotFoundError:
        combined = new_rows

    combined.to_csv(path, index=False)
    return combined
