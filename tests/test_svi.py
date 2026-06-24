import numpy as np
import pandas as pd

from volsurface.svi import SVIParams, fit_surface, fit_svi_slice


def test_svi_fits_synthetic_smile_recovered_with_low_error():
    """Generate a smile from known SVI params (plus tiny noise), then check
    the fit recovers it with small residual error."""
    true_params = SVIParams(a=0.04, b=0.2, rho=-0.5, m=0.0, sigma=0.2)
    ttm = 0.25

    k = np.linspace(-0.3, 0.3, 25)
    rng = np.random.default_rng(0)
    true_iv = true_params.implied_vol(k, ttm)
    noisy_iv = true_iv + rng.normal(0, 0.001, len(k))

    fitted_params, rmse = fit_svi_slice(k, noisy_iv, ttm)
    assert rmse < 0.01


def test_butterfly_arbitrage_check_flags_bad_params():
    bad_params = SVIParams(a=0.01, b=3.0, rho=0.9, m=0.0, sigma=0.1)  # b*(1+|rho|) = 5.7 > 4
    assert not bad_params.butterfly_arbitrage_ok()

    good_params = SVIParams(a=0.04, b=0.2, rho=-0.5, m=0.0, sigma=0.2)
    assert good_params.butterfly_arbitrage_ok()


def test_fit_surface_runs_on_multiple_expiries():
    rng = np.random.default_rng(1)
    rows = []
    for ttm, expiry in [(0.1, "2024-02-01"), (0.25, "2024-03-15"), (0.5, "2024-06-01")]:
        params = SVIParams(a=0.03 + ttm * 0.02, b=0.2, rho=-0.5, m=0.0, sigma=0.2)
        k = np.linspace(-0.2, 0.2, 15)
        iv = params.implied_vol(k, ttm) + rng.normal(0, 0.001, len(k))
        for ki, ivi in zip(k, iv):
            rows.append({"expiry": expiry, "ttm": ttm, "log_moneyness": ki, "implied_vol": ivi})

    df = pd.DataFrame(rows)
    results = fit_surface(df)
    assert len(results) == 3
    for expiry, (params, rmse) in results.items():
        assert rmse < 0.02
