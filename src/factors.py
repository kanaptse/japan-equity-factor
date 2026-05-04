"""Factor construction utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS_6M = 126
TRADING_DAYS_12M = 252


def load_price_data(data_dir) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load adjusted close, volume, and daily returns matrices."""
    adj_close = pd.read_csv(data_dir / "processed" / "adjusted_close.csv", index_col=0, parse_dates=True)
    volume = pd.read_csv(data_dir / "processed" / "volume.csv", index_col=0, parse_dates=True)
    daily_returns = pd.read_csv(data_dir / "processed" / "daily_returns.csv", index_col=0, parse_dates=True)
    return adj_close, volume, daily_returns


def month_end_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert a daily matrix to month-end observations."""
    return frame.sort_index().resample("ME").last()


def cross_sectional_rank(frame: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    """Percentile rank each row cross-sectionally."""
    return frame.rank(axis=1, pct=True, ascending=ascending)


def to_long(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Convert a date x ticker matrix to a long frame."""
    return frame.rename_axis(index="date", columns="ticker").stack(future_stack=True).rename(name).reset_index()


def build_price_factor_panel(
    adj_close: pd.DataFrame,
    volume: pd.DataFrame,
    daily_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Build monthly price/volume factor panel with forward returns."""
    monthly_prices = month_end_frame(adj_close)
    monthly_volume = month_end_frame(volume)
    monthly_returns = monthly_prices.pct_change()

    raw_factors = {
        "mom_12_1": monthly_prices.shift(1) / monthly_prices.shift(12) - 1.0,
        "mom_6_1": monthly_prices.shift(1) / monthly_prices.shift(6) - 1.0,
        "mom_3_1": monthly_prices.shift(1) / monthly_prices.shift(3) - 1.0,
        "mom_12_0": monthly_prices / monthly_prices.shift(12) - 1.0,
        "reversal_1m": -monthly_returns,
        "high_vol_6m": daily_returns.rolling(TRADING_DAYS_6M, min_periods=84).std().resample("ME").last()
        * np.sqrt(252),
        "volume_trend_3m_12m": (
            monthly_volume.rolling(3, min_periods=2).mean()
            / monthly_volume.rolling(12, min_periods=6).mean()
            - 1.0
        ),
        "proximity_52w_high": monthly_prices
        / adj_close.rolling(TRADING_DAYS_12M, min_periods=180).max().resample("ME").last(),
    }

    panel_parts = []
    for factor_name, values in raw_factors.items():
        ranked = cross_sectional_rank(values)
        factor_long = to_long(values, f"{factor_name}_raw").merge(
            to_long(ranked, f"{factor_name}_rank"),
            on=["date", "ticker"],
            how="outer",
        )
        panel_parts.append(factor_long)

    panel = panel_parts[0]
    for part in panel_parts[1:]:
        panel = panel.merge(part, on=["date", "ticker"], how="outer")

    forward_returns = monthly_returns.shift(-1)
    panel = panel.merge(
        to_long(forward_returns, "forward_1m_return"),
        on=["date", "ticker"],
        how="left",
    )
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def build_old_style_factor_panel(
    adj_close: pd.DataFrame,
    daily_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Build the original daily-window factor panel used in archived tests.

    This implementation uses trading-day windows:
    - 12-1 momentum: 252 trading-day lookback with 21 trading-day skip.
    - high volatility: 126 trading-day rolling volatility with full window.
    """
    rebalance_dates = pd.DatetimeIndex(
        pd.Series(adj_close.index, index=adj_close.index).groupby(adj_close.index.to_period("M")).max().values,
        name="date",
    )
    rebalance_prices = adj_close.reindex(rebalance_dates)
    forward_returns = rebalance_prices.shift(-1) / rebalance_prices - 1.0

    mom_12_1 = adj_close.shift(21) / adj_close.shift(252 + 21) - 1.0
    high_vol_6m = daily_returns.rolling(TRADING_DAYS_6M, min_periods=TRADING_DAYS_6M).std() * np.sqrt(252)

    mom_12_1 = mom_12_1.reindex(rebalance_dates)
    high_vol_6m = high_vol_6m.reindex(rebalance_dates)

    raw_factors = {
        "old_mom_12_1": mom_12_1,
        "old_high_vol_6m": high_vol_6m,
    }

    panel_parts = []
    for factor_name, values in raw_factors.items():
        ranked = cross_sectional_rank(values)
        factor_long = to_long(values, f"{factor_name}_raw").merge(
            to_long(ranked, f"{factor_name}_rank"),
            on=["date", "ticker"],
            how="outer",
        )
        panel_parts.append(factor_long)

    panel = panel_parts[0]
    for part in panel_parts[1:]:
        panel = panel.merge(part, on=["date", "ticker"], how="outer")

    panel = panel.merge(to_long(forward_returns, "forward_1m_return"), on=["date", "ticker"], how="left")
    panel["old_mom_highvol_score"] = 0.5 * panel["old_mom_12_1_rank"] + 0.5 * panel["old_high_vol_6m_rank"]
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def add_composite_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """Add common composite scores used in the project."""
    out = panel.copy()
    out["mom_highvol_score"] = 0.5 * out["mom_12_1_rank"] + 0.5 * out["high_vol_6m_rank"]
    return out


def filter_dates(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    date_col: str = "date",
) -> pd.DataFrame:
    """Filter a long frame by inclusive date range."""
    dates = pd.to_datetime(frame[date_col])
    return frame.loc[(dates >= start) & (dates <= end)].copy()
