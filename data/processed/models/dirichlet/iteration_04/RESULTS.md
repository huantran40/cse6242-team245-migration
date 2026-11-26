# Dirichlet-multinomial rent model

Historical baseline: approximate moving years 2016–2019.
Train on 2020; predict 2021 (IRS 2021–2022). Rents remain ACS 2019 median gross rents.

| Model | Average route-share error, percentage points |
| --- | ---: |
| Historical baseline | 0.184138288 |
| Ordinary rent model | 0.179086349 |
| Dirichlet-multinomial rent model | 0.179009133 |

The Dirichlet model reduces historical-baseline error by 2.7855%.
It has lower error than the baseline for 29 origins and lower
error than the ordinary rent model for 33 origins, out of 51.
The comparison covers 2,538 reported routes.

## Model

The destination mean shares retain the historical offset and rent adjustment:
`p = softmax(log(historical_share) + beta * rent_gap / 100)`.
The Dirichlet-multinomial parameters are `alpha = concentration * p`.
SciPy estimates both a shared rent coefficient and concentration by maximum
likelihood, using only training counts. This fit is not a Bayesian posterior.

- Rent coefficient per $100 monthly savings: 0.017811269.
- Shared concentration: 4585.728206.
- Training variance multipliers relative to multinomial: 4.57–157.31.

Smaller concentration permits more variation around the predicted shares.
For an origin with total N, the variance multiplier is `(N + concentration) /
(1 + concentration)`. A single concentration therefore permits different
inflation factors for origins with different totals.

## Evaluation

The prediction CSV excludes test counts. Evaluation uses the same reported
destinations for all models and normalizes mean shares to that set. When
destinations are missing, the count likelihood retains the corresponding subset
of alpha parameters; it does not reset their concentration to the full value.
Unknown and suppressed counts remain unknown. Predicted counts use observed
test outbound totals, rather than forecasting total departures.

`model_comparison.csv` also reports average test log probability per origin;
higher is better. This measures the probability assigned to the observed count
allocations, whereas mean absolute error measures destination-share accuracy.
The historical Dirichlet benchmark separately fits its concentration on 2020
with the rent coefficient fixed at zero.

## Limits and reproduction

There is one training year, one shared rent effect, and one shared concentration.
Extra variation does not correct omitted predictors or establish causation.
Historical shares and rents are treated as fixed. No confidence or credible
intervals are calculated here. The preceding Bayesian model's intervals do not
apply to this model. Model development has already inspected test outcomes.

Approximate moving years subtract one from IRS destination filing years and
are not recorded move dates. This target precedes the IRS 2022–2023 matching break.

Run `python src/model_rent_migration_dirichlet.py --run-name iteration_04_reproduction`
from the project root in the project environment. Existing output folders are
protected. This experiment writes only its separate output files, not SQLite.

Method: [SciPy Dirichlet-multinomial distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.dirichlet_multinomial.html).
