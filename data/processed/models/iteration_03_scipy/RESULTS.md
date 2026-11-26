# Rent-model evaluation: 2021

Year convention: **approximate moving years**. Historical baseline: 2016–2019.
Training: 2020. Test IRS comparison: 2021–2022.

| Model | Average route-share error, percentage points |
| --- | ---: |
| Historical baseline | 0.184138288 |
| Rent model | 0.179086349 |

Rent reduces baseline error by **2.7436%**, with lower error for
29 of 51 origins across 2,538 routes.
The coefficient is 0.017981886 per $100 of monthly 2019 rent savings.
The unnormalized route-weight multiplier is 1.018144534.

SciPy fits the coefficient using Brent's method on the Poisson score equation.
Historical shares are offsets, with separate totals for each training origin/year.
Predictions are normalized within each origin. Test counts do not enter fitting.

Evaluation uses the same observed destination set for both models. Missing and
suppressed values remain unknown. Counts calculated using observed test outbound
totals describe destination allocations rather than forecasts of departures.

Approximate moving year subtracts one from the IRS destination filing year;
it is not a recorded move date. Rent associations are not causal estimates.
An IRS comparison ending in 2023 crosses a matching-method change.
This is an exploratory iteration after previous outcomes were inspected.
See MODELING.md and reports/iterations for methods and earlier results.
