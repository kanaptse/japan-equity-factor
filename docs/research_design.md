# Research Design

## Goal

This project evaluates whether simple, interpretable price-based factors can
produce a robust long-only rotation strategy within Japan large-cap equities.

The main methodological choice is to separate strategy development from final
validation. This is intended to show explicit awareness of data snooping,
overfitting, and post-selection bias.

## Pre-Defined Sample Split

The monthly sample is split before final strategy selection:

| Sample | Period | Role |
|---|---|---|
| Full available data | 2016-01 to 2026-04 | Data engineering audit only |
| Development | 2016-01 to 2024-04 | Factor construction, factor comparison, strategy design |
| Out-of-sample | 2024-05 to 2026-04 | Final locked-strategy validation |

The first data-quality stage can inspect the full available dataset for
coverage, missingness, duplicate records, and benchmark alignment. These checks
are data engineering checks, not return-based strategy selection.

The development sample is allowed to inform:

- Factor definitions.
- Momentum and volatility window choices.
- Long-only versus long-short construction.
- Top percentile selection.
- Rebalance frequency.
- Transaction cost assumption.
- Whether ML is worth keeping as a main strategy or only a benchmark.

The out-of-sample sample is not allowed to inform:

- New factor selection.
- Parameter changes.
- Portfolio construction changes.
- Whether to add or remove sector caps, regime filters, or ML features.
- Final strategy replacement.

## Locked Final Candidate

The current locked candidate is:

```text
Universe: current Nikkei 225 cleaned universe
Signal: 0.5 * mom_12_1_rank + 0.5 * high_vol_6m_rank
Portfolio: long top 15%
Weighting: equal weight
Rebalance: monthly
Transaction cost: 20 bps one-way turnover cost
```

The main case applies 20 bps to standard one-way turnover,
`0.5 * sum(abs(delta weights))`. A conservative sensitivity applies the same
20 bps to the full absolute weight change, `sum(abs(delta weights))`.

The rule is intentionally low-dimensional. It uses two stock-level signals and
one portfolio threshold, which makes it easier to explain and less flexible than
a large machine learning model.

## Interpretation Discipline

Development-sample results should be described as research and model selection.
They are useful for understanding the signal, but they are not final proof of
performance.

Out-of-sample results should be described as validation of the locked rule. The
OOS period is short, so the point estimate should be reported together with a
confidence interval and a note that statistical power is limited.



## Key Limitations

- The universe uses current Nikkei 225 constituents rather than historical
  point-in-time membership, so survivorship bias remains.
- Yahoo Finance data can contain missing prices, adjusted-price issues, or
  stale fields.
- Current yfinance fundamentals are not historical point-in-time data, so value
  factor tests are indicative only.
- The OOS period is only 24 months, so confidence intervals are wide.
