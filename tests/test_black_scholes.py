from volsurface.black_scholes import bs_price, greeks, implied_vol


def test_known_atm_call_price():
    price = bs_price(spot=100, strike=100, rate=0.05, vol=0.20, ttm=1.0, option_type="call")
    assert abs(price - 10.4506) < 0.01


def test_implied_vol_round_trip():
    true_vol = 0.30
    price = bs_price(100, 95, 0.03, true_vol, 0.5, "put")
    recovered = implied_vol(price, 100, 95, 0.03, 0.5, "put")
    assert abs(recovered - true_vol) < 1e-6


def test_gamma_positive_and_same_for_call_and_put():
    call_g = greeks(100, 100, 0.03, 0.2, 0.5, "call")
    put_g = greeks(100, 100, 0.03, 0.2, 0.5, "put")
    assert call_g["gamma"] > 0
    assert abs(call_g["gamma"] - put_g["gamma"]) < 1e-9


def test_gamma_increases_as_expiry_approaches_for_atm_option():
    """The textbook 'gamma spikes near expiry, ATM' effect."""
    g_far = greeks(100, 100, 0.03, 0.2, 0.5, "call")
    g_near = greeks(100, 100, 0.03, 0.2, 0.02, "call")
    assert g_near["gamma"] > g_far["gamma"]
