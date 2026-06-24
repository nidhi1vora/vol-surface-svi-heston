"""3D vol surface and Greeks plots via plotly, saved as standalone HTML
(no display server assumed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .svi import SVIParams


def plot_raw_surface(chain_df: pd.DataFrame, output_path: str) -> None:
    fig = go.Figure(data=[go.Scatter3d(
        x=chain_df["log_moneyness"], y=chain_df["ttm"] * 365, z=chain_df["implied_vol"],
        mode="markers", marker=dict(size=3, color=chain_df["implied_vol"], colorscale="Viridis"),
    )])
    fig.update_layout(
        title="Raw SPY Implied Volatility Surface (live chain)",
        scene=dict(xaxis_title="Log-moneyness ln(K/S)", yaxis_title="Days to expiry", zaxis_title="Implied vol"),
    )
    fig.write_html(output_path)


def plot_svi_fit_overlay(chain_df: pd.DataFrame, svi_by_expiry: dict[str, tuple[SVIParams, float]], output_path: str) -> None:
    fig = go.Figure()
    for expiry, group in chain_df.groupby("expiry"):
        params, rmse = svi_by_expiry[expiry]
        ttm = group["ttm"].iloc[0]

        fig.add_trace(go.Scatter(
            x=group["log_moneyness"], y=group["implied_vol"], mode="markers",
            name=f"{expiry} market", marker=dict(size=5),
        ))

        k_grid = np.linspace(group["log_moneyness"].min(), group["log_moneyness"].max(), 100)
        fig.add_trace(go.Scatter(
            x=k_grid, y=params.implied_vol(k_grid, ttm), mode="lines",
            name=f"{expiry} SVI fit (RMSE={rmse:.3f})",
        ))

    fig.update_layout(title="SVI Fit vs. Market Smile, by Expiry", xaxis_title="Log-moneyness", yaxis_title="Implied vol")
    fig.write_html(output_path)


def plot_greeks(greeks_df: pd.DataFrame, output_path: str) -> None:
    fig = go.Figure()
    for expiry, group in greeks_df.groupby("expiry"):
        fig.add_trace(go.Scatter(x=group["moneyness"], y=group["gamma"], mode="lines", name=f"{expiry} gamma"))

    fig.update_layout(
        title="Gamma vs. Moneyness, by Expiry (gamma spikes ATM and near expiry)",
        xaxis_title="Moneyness (K/S)", yaxis_title="Gamma",
    )
    fig.write_html(output_path)
