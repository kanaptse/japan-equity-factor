"""Shared project configuration."""

from __future__ import annotations

import pandas as pd


DEVELOPMENT_START = pd.Timestamp("2016-01-01")
DEVELOPMENT_END = pd.Timestamp("2024-04-30")
OOS_START = pd.Timestamp("2024-05-01")
OOS_END = pd.Timestamp("2026-04-30")

# Factor panels are indexed by signal date, while performance is measured using
# the following month's return. These boundaries keep the return periods aligned
# with the research split above.
DEVELOPMENT_SIGNAL_START = pd.Timestamp("2016-01-31")
DEVELOPMENT_SIGNAL_END = pd.Timestamp("2024-03-31")
OOS_SIGNAL_START = pd.Timestamp("2024-04-30")
OOS_SIGNAL_END = pd.Timestamp("2026-03-31")

FINAL_SIGNAL_WEIGHTS = {
    "mom_12_1_rank": 0.5,
    "high_vol_6m_rank": 0.5,
}

FINAL_TOP_PERCENTILE = 0.15
TRANSACTION_COST_BPS = 20
