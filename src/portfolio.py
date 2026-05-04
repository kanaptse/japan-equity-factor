"""Portfolio construction and weighting utilities."""

from __future__ import annotations

import pandas as pd


def equal_weight_top_quantile(
    panel: pd.DataFrame,
    score_col: str,
    top_pct: float,
    date_col: str = "date",
    ticker_col: str = "ticker",
) -> pd.DataFrame:
    """Build equal weights for the top score quantile on each date."""
    weights = []
    for date, group in panel.groupby(date_col):
        valid = group[[ticker_col, score_col]].dropna().sort_values(score_col, ascending=False)
        if valid.empty:
            continue
        n_select = max(1, int(round(len(valid) * top_pct)))
        selected = valid.head(n_select).copy()
        selected["weight"] = 1.0 / len(selected)
        selected[date_col] = date
        weights.append(selected[[date_col, ticker_col, "weight"]])
    if not weights:
        return pd.DataFrame(columns=[date_col, ticker_col, "weight"])
    return pd.concat(weights, ignore_index=True)


def calculate_turnover(weights: pd.DataFrame, convention: str = "one_way") -> pd.Series:
    """Calculate turnover from date/ticker/weight records.

    Conventions:
    - one_way: 0.5 * sum(abs(delta weights)); standard one-way turnover.
    - full_change: sum(abs(delta weights)); conservative full absolute change.
    """
    if weights.empty:
        return pd.Series(dtype=float)
    matrix = weights.pivot(index="date", columns="ticker", values="weight").fillna(0.0).sort_index()
    gross_change = matrix.diff().abs().sum(axis=1)
    if convention == "one_way":
        turnover = gross_change / 2.0
    elif convention == "full_change":
        turnover = gross_change
    else:
        raise ValueError(f"Unknown turnover convention: {convention}")
    if len(turnover):
        turnover.iloc[0] = matrix.iloc[0].abs().sum()
    return turnover
