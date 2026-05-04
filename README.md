# Japan Equity Factor

Systematic Japan large-cap equity factor rotation study using a pre-defined
development / out-of-sample split.

**Key Results** (vs Nikkei 225 benchmark):
- **OOS Sharpe**: 1.87 vs 1.06 (+76%)
- **Combined Sharpe**: 1.36 vs 0.71 (+92%)
- **OOS Annual Return**: 53.1% vs 24.2%

## Objective

Build a reproducible research workflow for a long-only Japan large-cap equity
rotation strategy. The project deliberately separates strategy development from
final validation to reduce data snooping risk. Machine learning is tested as a
benchmark / enhancement, not as the primary final strategy.

## Research Design

The available monthly return sample is split before strategy selection:

| Sample | Period | Purpose |
|---|---|---|
| Full available data | 2016-01 to 2026-04 | Data engineering audit only |
| Development | 2016-02 to 2024-04 | Factor exploration, strategy design, parameter choice |
| Out-of-sample | 2024-05 to 2026-04 | Locked-strategy validation only |

The first data-quality notebook may inspect the full dataset for coverage,
missingness, and alignment issues. All factor choices, portfolio rules, and
transaction cost assumptions are selected using the development sample. The
out-of-sample period is reserved for evaluation and is not used for tuning.

Factor-panel dates are signal dates. The development signal-date window is
2016-01-31 to 2024-03-31, and the OOS signal-date window is 2024-04-30 to
2026-03-31, because each signal date maps to the following month's return.

See [docs/research_design.md](docs/research_design.md) for the full methodology.

## Current Strategy

The current active candidate is a simple long-only composite using monthly
signals:

```text
score = 0.5 * mom_12_1_rank + 0.5 * high_vol_6m_rank
portfolio = long top 15%
weighting = equal weight
rebalance = monthly
transaction cost = 20 bps standard one-way turnover cost
```

Current monthly factor definitions:

```text
mom_12_1 = monthly_prices.shift(1) / monthly_prices.shift(12) - 1
high_vol_6m = rolling 126 daily return volatility, min_periods = 84
```

The strategy is intentionally simple and interpretable. The old daily-window
implementation is retained as a robustness / implementation comparison, and ML
models are retained as benchmarks. The simple factor rule remains the main
result.

## Headline Results

### Development Period

| Strategy | Months | Ann Return | Ann Vol | Sharpe | Max DD | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| Nikkei 225 | 99 | 9.98% | 16.45% | 0.61 | -21.57% | - |
| Simple factor rule | 99 | 22.78% | 18.26% | 1.25 | -23.70% | 21.75% |
| ML (expanding window) | 51 | 20.39% | 20.20% | 1.01 | -11.90% | 61.85% |

### Out-of-Sample Period

| Strategy | Months | Ann Return | Ann Vol | Sharpe | Max DD | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| Nikkei 225 | 24 | 24.24% | 22.78% | 1.06 | -13.23% | - |
| Simple factor rule | 24 | 53.09% | 28.43% | 1.87 | -15.48% | 21.46% |
| ML (expanding window) | 24 | 51.88% | 24.20% | 2.14 | -11.76% | 63.38% |

### Combined Period

| Strategy | Months | Ann Return | Ann Vol | Sharpe | Max DD | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| Nikkei 225 | 123 | 12.63% | 17.82% | 0.71 | -21.57% | - |
| Simple factor rule | 123 | 28.20% | 20.69% | 1.36 | -23.70% | 21.08% |
| ML (expanding window) | 75 | 29.70% | 21.65% | 1.37 | -11.90% | 61.86% |

Note: ML requires 48-month warmup, so development starts from 2020-01 (51
months) instead of 2016-01 (99 months).

ML method: `sklearn.HistGradientBoostingRegressor` with expanding-window
training. Features are the same factor ranks used in the simple rule. Target
is next-month cross-sectional return rank.

ML produced higher OOS Sharpe (2.14 vs 1.87) but with 3x turnover. Given weak
Rank IC (t-stat < 1) and short OOS window, the simple rule remains the final
strategy.

## Data Limitations

Results should be interpreted with caution due to the following limitations:

1. **Survivorship Bias**: The universe is based on current (2026) Nikkei 225
   constituents. Stocks removed from the index between 2016-2024 due to poor
   performance, delisting, or corporate actions are excluded. This likely
   overstates strategy returns.

2. **No Delisted Stock Data**: Free data sources (Yahoo Finance) do not provide
   historical prices for delisted securities. Addressing survivorship bias
   would require commercial databases (Bloomberg, Refinitiv, Nikkei NEEDS).

3. **Short OOS Period**: The 24-month out-of-sample period is insufficient for
   robust inference. Bootstrap 95% CI for the OOS Sharpe ratio spans
   [0.22, 4.46], indicating high uncertainty.

4. **Static Universe**: The universe at each rebalance date should ideally
   reflect actual index membership at that point in time. The current
   implementation uses a forward-looking static universe.

## Environment

This project uses `uv` for dependency and virtual environment management.

```bash
uv sync
uv run jupyter lab
```

On macOS, `xgboost` requires the OpenMP runtime:

```bash
arch -arm64 brew install libomp
```

## Universe

The universe is the Nikkei 225 constituent list from the official Nikkei
Indexes site. See [Data Limitations](#data-limitations) for caveats.

```bash
uv run python scripts/fetch_nikkei225_universe.py
uv run jupyter nbconvert --to notebook --execute notebooks/01_data_quality.ipynb --inplace
```

## Repository Layout

```text
japan-equity-factor/
├── data/              # raw and processed data
├── docs/              # methodology notes
├── notebooks/         # research notebooks
├── reports/           # final report assets
├── results/           # generated CSV outputs
├── scripts/           # data fetching scripts
└── src/               # reusable research utilities
```

See [docs/research_design.md](docs/research_design.md) for methodology details.
