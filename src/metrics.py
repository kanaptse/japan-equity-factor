"""Performance and statistical metric utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


MONTHS_PER_YEAR = 12


def max_drawdown(returns: pd.Series) -> float:
    """Calculate max drawdown from a periodic return series."""
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    wealth = (1.0 + clean).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def annualized_return(returns: pd.Series, periods_per_year: int = MONTHS_PER_YEAR) -> float:
    """Calculate geometric annualized return."""
    clean = returns.dropna()
    if clean.empty:
        return np.nan
    total_return = (1.0 + clean).prod()
    years = len(clean) / periods_per_year
    if years <= 0:
        return np.nan
    return float(total_return ** (1.0 / years) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = MONTHS_PER_YEAR) -> float:
    """Calculate annualized volatility."""
    clean = returns.dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, periods_per_year: int = MONTHS_PER_YEAR) -> float:
    """Calculate annualized Sharpe ratio using zero cash return."""
    ann_vol = annualized_volatility(returns, periods_per_year)
    if pd.isna(ann_vol) or ann_vol == 0:
        return np.nan
    return float(annualized_return(returns, periods_per_year) / ann_vol)


def performance_summary(
    returns: pd.Series,
    periods_per_year: int = MONTHS_PER_YEAR,
    label: str | None = None,
) -> pd.Series:
    """Return a compact performance summary."""
    clean = returns.dropna()
    summary = pd.Series(
        {
            "n_months": len(clean),
            "annualized_return": annualized_return(clean, periods_per_year),
            "annualized_volatility": annualized_volatility(clean, periods_per_year),
            "sharpe_ratio": sharpe_ratio(clean, periods_per_year),
            "max_drawdown": max_drawdown(clean),
            "monthly_hit_rate": float((clean > 0).mean()) if len(clean) else np.nan,
            "best_month": float(clean.max()) if len(clean) else np.nan,
            "worst_month": float(clean.min()) if len(clean) else np.nan,
        }
    )
    if label is not None:
        summary.name = label
    return summary


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.Series:
    """Bootstrap a confidence interval for annualized Sharpe."""
    clean = returns.dropna().to_numpy()
    if len(clean) < 2:
        return pd.Series(
            {
                "sharpe_ratio": np.nan,
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "bootstrap_std": np.nan,
            }
        )

    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_bootstrap):
        sample = pd.Series(rng.choice(clean, size=len(clean), replace=True))
        estimates.append(sharpe_ratio(sample))

    estimates = np.array(estimates, dtype=float)
    estimates = estimates[~np.isnan(estimates)]
    alpha = 1.0 - confidence
    return pd.Series(
        {
            "sharpe_ratio": sharpe_ratio(pd.Series(clean)),
            "ci_lower": float(np.quantile(estimates, alpha / 2.0)),
            "ci_upper": float(np.quantile(estimates, 1.0 - alpha / 2.0)),
            "bootstrap_std": float(np.std(estimates, ddof=1)),
        }
    )
