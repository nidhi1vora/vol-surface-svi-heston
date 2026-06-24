import os

from volsurface.surface_dynamics import append_snapshot, summarize_slice
from volsurface.svi import SVIParams


def test_summarize_slice_has_expected_fields():
    params = SVIParams(a=0.04, b=0.2, rho=-0.5, m=0.0, sigma=0.2)
    summary = summarize_slice("2024-06-01", 0.25, params, rmse=0.01)
    assert {"snapshot_date", "expiry", "atm_vol", "atm_skew", "svi_rmse"}.issubset(summary.keys())
    assert summary["atm_vol"] > 0


def test_negative_rho_produces_negative_atm_skew():
    """Negative spot-vol correlation (the typical equity-index case) should
    produce a downward-sloping smile near the money (lower IV for higher
    strikes), i.e. negative atm_skew."""
    params = SVIParams(a=0.04, b=0.2, rho=-0.8, m=0.0, sigma=0.2)
    summary = summarize_slice("2024-06-01", 0.25, params, rmse=0.01)
    assert summary["atm_skew"] < 0


def test_append_snapshot_writes_and_dedupes(tmp_path):
    path = str(tmp_path / "history.csv")
    params = SVIParams(a=0.04, b=0.2, rho=-0.5, m=0.0, sigma=0.2)
    svi_by_expiry = {"2024-06-01": (params, 0.01)}
    ttm_by_expiry = {"2024-06-01": 0.25}

    append_snapshot(svi_by_expiry, ttm_by_expiry, path)
    result = append_snapshot(svi_by_expiry, ttm_by_expiry, path)  # same day, same expiry -> dedupe

    assert len(result) == 1
    assert os.path.exists(path)
