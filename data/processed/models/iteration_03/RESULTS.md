# Rent-model evaluation: 2021

Year convention: **approximate moving years**. Baseline: 2016–2019. Training: 2020.
Test: 2021, using the IRS 2021–2022 comparison.

The **rent model** had lower average absolute route-share error.

| Measure | Historical baseline | Rent model |
| --- | ---: | ---: |
| Average route error, percentage points | 0.184138 | 0.179086 |
| Equal-origin average error, percentage points | 0.184233 | 0.179211 |
| Origins with lower error | 22 | 29 |

Rent-model route error reduction relative to baseline: 2.74%.
The comparison covers 2,538 routes across 51 origins.

The fitted rent coefficient was 0.017982 per $100 of monthly
2019 rent savings. Its weight multiplier is 1.018145; final shares
are normalized within each origin. The coefficient is not a causal estimate.

Each training origin/year has its own outbound total and intercept. The rent
coefficient is shared across all selected training years. No test counts enter fitting.
Predicted counts use the observed test outbound total and therefore describe
conditional destination allocations, not forecasts of total departures.

Suppressed and missing counts remain unknown. Baseline routes require known
counts in every selected historical year. Both predictions and actual shares are compared over the same
observable test destinations. See route_coverage.csv for exclusions.

Approximate moving years subtract one from the IRS destination filing year;
addresses observed at filing do not establish exact calendar move dates. An IRS
comparison ending in 2023 also crosses the matching-method change. These sources
of uncertainty limit interpretation of the model comparison.

This is a documented revision after the original 2022 filing-year results were
examined. It is not a completely untouched test exercise at the project level.
See MODELING.md at the project root and reports/iterations for previous methods.
