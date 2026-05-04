# Notebooks

The old exploratory notebooks are kept in `notebooks/archive/`.

The active notebook flow is rebuilt around a fixed development / out-of-sample
split.

## Sample Policy

| Sample | Period | Allowed Use |
|---|---|---|
| Full available data | 2016-01 to 2026-04 | Data audit only: coverage, missingness, schema checks, benchmark alignment |
| Development | 2016-01 to 2024-04 | Factor exploration, strategy design, parameter selection |
| Out-of-sample | 2024-05 to 2026-04 | Evaluate the locked final strategy only |

The first notebook may inspect full available data for data quality. It should
not use OOS returns to choose factors, tune parameters, or select the final
strategy.

Universe and data-quality exclusion rules should be defined using development
period information where possible. OOS data-quality issues should be reported,
not used to revise the strategy.

## Active Flow

1. `01_data_quality.ipynb`
   - Full data audit and development-period exclusion rule definition.

2. `02_development_factor_research.ipynb`
   - Development-sample factor construction and evaluation.

3. `03_development_strategy_selection.ipynb`
   - Development-sample baseline, long-only choice, momentum/high-vol composite,
     and portfolio construction selection.

4. `04_locked_oos_validation.ipynb`
   - Locked final strategy validation on the OOS period.

5. `05_ml_benchmark.ipynb`
   - ML benchmark using expanding-window validation. This is a comparison, not
     the final strategy unless it beats the locked simple rule without leakage.

6. `06_final_report_tables.ipynb`
   - Clean tables and figures for README / report.

7. `07_implementation_comparison.ipynb`
   - Compare the active monthly signal implementation with the original
     daily-window implementation and audit missing forward returns.

8. `08_ml_implementation_comparison.ipynb`
   - Compare same-feature sklearn gradient boosting, same-feature XGBoost,
     old XGBoost OOS slice, and the simple benchmark.

## Final Locked Rule

```text
score = 0.5 * mom_12_1_rank + 0.5 * high_vol_6m_rank
portfolio = long top 15%
weighting = equal weight
rebalance = monthly
transaction cost = 20 bps one-way turnover cost
```

The main case uses standard one-way turnover:

```text
turnover = 0.5 * sum(abs(delta weights))
```

A conservative sensitivity case is also reported:

```text
turnover = sum(abs(delta weights))
```
