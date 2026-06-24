"""Lightweight daily collector: fits SVI to today's chain and appends the
ATM-vol/skew summary to history/surface_snapshots.csv.

Run this once per trading day (e.g. via a scheduled task) to build up a
real historical record of surface dynamics. A 30-consecutive-day study
(e.g. skew steepening into an FOMC date) requires running this for 30
actual trading days -- there's no way to backfill it with free historical
options-chain data; see the main README.

Usage:
    python run_daily_snapshot.py
"""
from __future__ import annotations

from volsurface.data import fetch_full_chain
from volsurface.surface_dynamics import append_snapshot
from volsurface.svi import fit_surface


def main() -> None:
    df = fetch_full_chain(max_expiries=8)
    svi_by_expiry = fit_surface(df)
    ttm_by_expiry = df.groupby("expiry")["ttm"].first().to_dict()

    history = append_snapshot(svi_by_expiry, ttm_by_expiry)
    today_rows = history[history["snapshot_date"] == history["snapshot_date"].max()]
    print(today_rows[["snapshot_date", "expiry", "atm_vol", "atm_skew", "svi_rmse"]].to_string(index=False))
    print(f"\nTotal snapshots on file: {len(history)} rows across {history['snapshot_date'].nunique()} day(s)")


if __name__ == "__main__":
    main()
