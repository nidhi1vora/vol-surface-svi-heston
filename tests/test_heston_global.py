import numpy as np
import pandas as pd

from volsurface.heston_global import HestonParams, calibrate_global, heston_price


def test_heston_price_call_put_parity():
    params = HestonParams(kappa=2.0, theta=0.04, sigma=0.4, rho=-0.5, v0=0.04)
    call = heston_price(100, 100, 0.03, 0.5, params, "call")
    put = heston_price(100, 100, 0.03, 0.5, params, "put")
    parity_rhs = 100 - 100 * np.exp(-0.03 * 0.5)
    assert abs((call - put) - parity_rhs) < 1e-6


def test_calibrate_global_fits_synthetic_surface_with_low_rmse():
    true_params = HestonParams(kappa=2.0, theta=0.04, sigma=0.4, rho=-0.5, v0=0.04)
    spot, rate = 100.0, 0.03

    rows = []
    for ttm, expiry in [(0.1, "e1"), (0.3, "e2")]:
        for strike in [90, 95, 100, 105, 110]:
            option_type = "put" if strike <= spot else "call"
            price = heston_price(spot, strike, rate, ttm, true_params, option_type)
            rows.append({"expiry": expiry, "ttm": ttm, "strike": strike, "option_type": option_type,
                         "mid_price": price, "spot": spot})

    df = pd.DataFrame(rows)
    _, rmse = calibrate_global(df, rate, max_expiries=2, max_quotes_per_expiry=5, max_iterations=30)
    assert rmse < 0.05
