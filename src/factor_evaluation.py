"""Rank IC, factor spread, and factor correlation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_ic_by_date(
    panel: pd.DataFrame,
    factor_cols: list[str],
    target_col: str = "forward_1m_return",
) -> pd.DataFrame:
    """Calculate cross-sectional Spearman Rank IC by date."""
    records = []
    for date, group in panel.groupby("date"):
        for factor in factor_cols:
            valid = group[[factor, target_col]].dropna()
            ic = valid[factor].corr(valid[target_col], method="spearman") if len(valid) >= 10 else np.nan
            records.append({"date": date, "factor": factor, "rank_ic": ic, "n_obs": len(valid)})
    return pd.DataFrame(records)


def summarize_rank_ic(ic_by_date: pd.DataFrame) -> pd.DataFrame:
    """Summarize Rank IC by factor."""
    grouped = ic_by_date.groupby("factor")["rank_ic"]
    summary = grouped.agg(["count", "mean", "std"]).rename(
        columns={"count": "n_months", "mean": "mean_rank_ic", "std": "std_rank_ic"}
    )
    summary["ic_t_stat"] = summary["mean_rank_ic"] / (summary["std_rank_ic"] / np.sqrt(summary["n_months"]))
    summary["ic_hit_rate"] = ic_by_date.groupby("factor")["rank_ic"].apply(lambda s: (s.dropna() > 0).mean())
    return summary.reset_index().sort_values("mean_rank_ic", ascending=False)


def average_signal_correlation(panel: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """Average cross-sectional Spearman correlations between signals."""
    corr_mats = []
    for _, group in panel.groupby("date"):
        corr = group[factor_cols].corr(method="spearman")
        if not corr.empty:
            corr_mats.append(corr)
    if not corr_mats:
        return pd.DataFrame(index=factor_cols, columns=factor_cols, dtype=float)
    return sum(corr_mats) / len(corr_mats)
