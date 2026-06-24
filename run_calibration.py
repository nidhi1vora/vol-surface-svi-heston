"""End-to-end: fetch today's real, live SPY option chain, build the raw IV
surface, fit SVI slice-by-slice (with arbitrage checks), calibrate Heston
globally across the surface, compare RMSE, compute the Greeks surface,
and save a daily snapshot for the surface-dynamics history.

Usage:
    python run_calibration.py
"""
from __future__ import annotations

from volsurface.data import fetch_full_chain
from volsurface.greeks_surface import compute_greeks_grid
from volsurface.heston_global import calibrate_global, heston_implied_vol_rmse
from volsurface.plotting import plot_greeks, plot_raw_surface, plot_svi_fit_overlay
from volsurface.surface_dynamics import append_snapshot
from volsurface.svi import fit_surface, flat_smile_rmse

RATE = 0.045


def main() -> None:
    print("Fetching today's real, live SPY option chain...")
    df = fetch_full_chain(max_expiries=8)
    print(f"Loaded {len(df)} quotes across {df['expiry'].nunique()} expiries.\n")

    print("Fitting SVI slice-by-slice (with butterfly + calendar arbitrage checks)...")
    svi_by_expiry = fit_surface(df)
    ttm_by_expiry = df.groupby("expiry")["ttm"].first().to_dict()

    total_market_quotes = 0
    weighted_rmse_sum = 0.0
    for expiry, (params, rmse) in svi_by_expiry.items():
        n = (df["expiry"] == expiry).sum()
        total_market_quotes += n
        weighted_rmse_sum += rmse * n
        butterfly_ok = "OK" if params.butterfly_arbitrage_ok() else "VIOLATED"
        print(f"  {expiry}: RMSE={rmse:.4f} vol pts  |  butterfly arb-free: {butterfly_ok}")
    svi_aggregate_rmse = weighted_rmse_sum / total_market_quotes
    print(f"\nSVI aggregate (quote-weighted) RMSE: {svi_aggregate_rmse:.4f} vol points\n")

    print("Calibrating Heston globally across a representative subset of the surface...")
    heston_params, heston_price_rmse = calibrate_global(df, RATE)
    heston_iv_rmse = heston_implied_vol_rmse(df, heston_params, RATE)
    print(f"Heston params: kappa={heston_params.kappa:.3f} theta={heston_params.theta:.4f} "
          f"sigma={heston_params.sigma:.3f} rho={heston_params.rho:.3f} v0={heston_params.v0:.4f}")
    print(f"Heston price RMSE: ${heston_price_rmse:.4f}")
    print(f"Heston implied-vol RMSE (full chain): {heston_iv_rmse:.4f} vol points\n")

    flat_rmse = flat_smile_rmse(df)

    print("=== SVI vs. Heston vs. flat-smile Black-Scholes (implied-vol RMSE) ===")
    print(f"Flat-smile Black-Scholes (single constant vol): {flat_rmse:.4f} vol points")
    print(f"Heston (global fit):                            {heston_iv_rmse:.4f} vol points  "
          f"({100 * (flat_rmse - heston_iv_rmse) / flat_rmse:+.1f}% vs. flat-smile)")
    print(f"SVI (slice-by-slice):                           {svi_aggregate_rmse:.4f} vol points  "
          f"({100 * (flat_rmse - svi_aggregate_rmse) / flat_rmse:+.1f}% vs. flat-smile)")

    spot = df["spot"].iloc[0]
    greeks_df = compute_greeks_grid(spot, RATE, svi_by_expiry, ttm_by_expiry)

    plot_raw_surface(df, "output/raw_surface.html")
    plot_svi_fit_overlay(df, svi_by_expiry, "output/svi_fit_overlay.html")
    plot_greeks(greeks_df, "output/greeks_gamma.html")
    print("\nSaved output/raw_surface.html, output/svi_fit_overlay.html, output/greeks_gamma.html")

    history = append_snapshot(svi_by_expiry, ttm_by_expiry)
    print(f"Appended today's snapshot to history/surface_snapshots.csv ({len(history)} total rows on file)")


if __name__ == "__main__":
    main()
