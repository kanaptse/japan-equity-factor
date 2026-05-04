"""Backtesting engine for factor and ML-ranked portfolios."""

from __future__ import annotations

import pandas as pd

from src.metrics import performance_summary
from src.portfolio import calculate_turnover, equal_weight_top_quantile


def backtest_long_only_top_quantile(
    panel: pd.DataFrame,
    score_col: str,
    top_pct: float,
    transaction_cost_bps: float = 20.0,
    turnover_convention: str = "one_way",
    return_col: str = "forward_1m_return",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Backtest a monthly equal-weight top-quantile strategy."""
    weights = equal_weight_top_quantile(panel, score_col=score_col, top_pct=top_pct)
    if weights.empty:
        returns = pd.DataFrame(columns=["gross_return", "turnover", "transaction_cost", "net_return"])
        return returns, weights, performance_summary(pd.Series(dtype=float))

    realized = weights.merge(
        panel[["date", "ticker", return_col]],
        on=["date", "ticker"],
        how="left",
    )
    missing = realized[return_col].isna()
    missing_by_date = realized.assign(missing_forward_return=missing).groupby("date")["missing_forward_return"].sum()
    missing_weight_by_date = (
        realized.assign(missing_weight=realized["weight"].where(missing, 0.0)).groupby("date")["missing_weight"].sum()
    )
    realized_valid = realized.dropna(subset=[return_col]).copy()
    gross = realized_valid.assign(weighted_return=realized_valid["weight"] * realized_valid[return_col]).groupby("date")[
        "weighted_return"
    ].sum()
    gross = gross.reindex(weights["date"].drop_duplicates().sort_values()).dropna()
    turnover = calculate_turnover(weights, convention=turnover_convention).reindex(gross.index).fillna(0.0)
    transaction_cost = turnover * transaction_cost_bps / 10_000.0
    returns = pd.DataFrame(
        {
            "gross_return": gross,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
        }
    )
    returns["missing_forward_return_count"] = missing_by_date.reindex(returns.index).fillna(0).astype(int)
    returns["missing_forward_return_weight"] = missing_weight_by_date.reindex(returns.index).fillna(0.0)
    returns["net_return"] = returns["gross_return"] - returns["transaction_cost"]
    summary = performance_summary(returns["net_return"])
    summary["avg_turnover"] = float(turnover.mean()) if len(turnover) else pd.NA
    summary["avg_active_names"] = float(weights.groupby("date")["ticker"].nunique().mean())
    summary["transaction_cost_bps"] = transaction_cost_bps
    summary["turnover_convention"] = turnover_convention
    summary["avg_missing_forward_return_count"] = float(returns["missing_forward_return_count"].mean())
    summary["max_missing_forward_return_weight"] = float(returns["missing_forward_return_weight"].max())
    return returns, weights, summary
