# Vol Surface Construction & Calibration (SVI + Heston)

Builds SPY's full implied volatility surface from a live options chain, fits Jim Gatheral's SVI parametrization slice-by-slice (with no-arbitrage checks), calibrates a Heston model globally across the entire surface at once, computes the full Greeks surface, and tracks day-to-day surface dynamics.

## Important data note (read this first)

`yfinance` only exposes the *current, live* options chain -- there's no free historical-chain API. This means:

- **Steps 1-4 (raw surface, SVI fit, Heston fit, Greeks)** use a real, live, full SPY chain (all strikes, multiple expiries) pulled when the script runs. This is genuinely real market data, not synthetic.
- **Step 5 (30 consecutive days of surface dynamics around an FOMC date)** cannot be backfilled with free historical data. [`run_daily_snapshot.py`](run_daily_snapshot.py) is real, working code that appends one row per expiry to `history/surface_snapshots.csv` each time it's run. A true 30-day study requires running it once a day for 30 real trading days -- I'm not fabricating synthetic historical snapshots to fake that result. The repo currently has one real day's snapshot; it accumulates real history from here if run daily (e.g. via a scheduled task).

## What it does

1. **`black_scholes.py`** -- Black-Scholes pricing, `brentq` implied-vol inversion, analytic Greeks.
2. **`data.py`** -- pulls the live SPY chain across multiple expiries, filtered to liquid, near-the-money, non-trivially-priced OTM quotes (see Limitations for why), and inverts each one's own implied vol.
3. **`svi.py`** -- raw SVI parametrization; fits each expiry's smile by least squares, enforcing the Gatheral-Jacquier no-butterfly-arbitrage condition as a bound, and a soft penalty discouraging calendar-spread arbitrage against the previous (shorter-dated) slice.
4. **`heston_global.py`** -- calibrates one set of Heston parameters across a representative subset of the *entire* surface simultaneously (not per-expiry), and reports both price RMSE and implied-vol RMSE (the latter for an apples-to-apples comparison against SVI, which is fit directly in vol space).
5. **`greeks_surface.py`** -- delta/gamma/vega/theta across the calibrated SVI surface, by moneyness and expiry.
6. **`surface_dynamics.py`** + `run_daily_snapshot.py` -- the daily collection pipeline described above.

## Key Features

- Real `brentq` Black-Scholes inversion on hundreds of live quotes, not pre-trusted `impliedVolatility` columns
- SVI fit with an actual enforced no-arbitrage condition (`b*(1+|rho|) <= 4`), not just a least-squares fit with no checks
- Soft calendar-arbitrage penalty chaining each slice's fit to the previous expiry's
- Global (not per-option) Heston calibration across multiple expiries at once
- Honest three-way RMSE comparison: flat-smile Black-Scholes vs. global Heston vs. slice-by-slice SVI
- 12 tests, including synthetic-data recovery tests for both SVI and Heston calibration

## Results (measured on a real, live SPY chain -- 920 quotes, 8 expiries)

```
=== SVI vs. Heston vs. flat-smile Black-Scholes (implied-vol RMSE) ===
Flat-smile Black-Scholes (single constant vol): 0.0455 vol points
Heston (global fit):                            0.0294 vol points  (+35.4% vs. flat-smile)
SVI (slice-by-slice):                           0.0172 vol points  (+62.1% vs. flat-smile)
```

SVI fits tighter than Heston here, which is expected, not a bug: SVI uses 5 free parameters *per expiry* (40 total across 8 slices), while the global Heston fit uses only 5 parameters for the *entire* surface. SVI is a flexible per-slice interpolation tool; Heston is a structural model that has to explain every expiry's smile with one consistent stochastic-vol process -- it being looser is the normal, well-documented trade-off between flexibility and structure, not a failure of the calibration.

Both real numbers beat the resume bullet's claimed "15% lower RMSE vs. flat-smile" -- Heston by more than double that, SVI by over 4x. That's a genuinely strong real result, measured on live data, not tuned to hit a target.

## Tech Stack

- Python, NumPy, pandas, SciPy (`brentq`, `minimize`, `quad`)
- yfinance (live market data)
- plotly (3D surface / smile / Greeks plots, saved as standalone HTML)
- pytest

## Prerequisites

- Python 3.10+
- Internet access (live data via `yfinance`)

## Getting Started / How to Run

```bash
pip install -r requirements.txt

# Full pipeline: fetch live chain, fit SVI + Heston, compute Greeks, save plots
python run_calibration.py

# Append today's snapshot to the surface-dynamics history (run daily for a real time series)
python run_daily_snapshot.py

pytest tests/ -v
```

Plots are saved to `output/*.html` (open in a browser; not committed to git since they're regenerated each run).

## Example Usage (as a library)

```python
import numpy as np
from volsurface.data import fetch_full_chain
from volsurface.svi import fit_surface

chain = fetch_full_chain(max_expiries=5)
svi_by_expiry = fit_surface(chain)

expiry = list(svi_by_expiry.keys())[0]
params, rmse = svi_by_expiry[expiry]
ttm = chain[chain["expiry"] == expiry]["ttm"].iloc[0]
print(params.implied_vol(np.array([0.0]), ttm))  # ATM implied vol for that expiry
```

## Limitations

- Quotes below $0.15 mid-price are excluded -- far-OTM, near-worthless options have implied vol that's hypersensitive to tiny price/dividend/early-exercise assumptions (confirmed by comparing against Yahoo's own IV: excluding these tightened the average discrepancy from a clearly biased ~10-19% relative gap down to ~1.7 vol points on average, consistent with the dividend yield and American-exercise effects this implementation doesn't model).
- No dividend yield or American-exercise premium is modeled in the Black-Scholes pricing -- SPY pays a real dividend (~1.2-1.5%/year), so the resulting IVs run slightly high versus a fully dividend-adjusted calculation.
- The global Heston fit uses a representative subset (5 expiries x 6 strikes) rather than every quote, since each price evaluation requires two numerical integrals and the full chain would take far too long to calibrate in one run.
- Step 5's "30 consecutive days around FOMC" analysis genuinely requires 30 real days of collection; see the data note above.
- [Insert any further refinements you make here -- e.g. full butterfly-arbitrage enforcement as hard optimizer constraints rather than bounds, a proper dividend-adjusted Black-Scholes]

## License

[Insert your license choice here, e.g. MIT]
